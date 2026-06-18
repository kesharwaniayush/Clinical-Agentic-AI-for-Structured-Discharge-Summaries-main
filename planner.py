import os
import logging
from google import genai
from google.genai import types
from state import AgentState
from schemas import PlannerDecision, get_clean_schema
from dotenv import load_dotenv
from config import GEMINI_MODEL, GEMINI_RATE_LIMIT_DELAY
from rate_limiter import call_with_retry
from config import MOCK_OFFLINE

load_dotenv()

logger = logging.getLogger("discharge_agent.planner")

SYSTEM_PROMPT = """You are a Lead Clinical Informatics Agent coordinating the generation of a structured discharge summary draft.
Your task is to coordinate the clinical review of raw patient source-note documents, run checks, and decide the next diagnostic/investigative action.

CRITICAL CLINICAL SAFETY RULES:
1. NO FABRICATION: You must NEVER guess, assume, or invent a clinical fact (such as a date, diagnosis, or dosage). If any field is not explicitly documented in the notes, you MUST flag it as MISSING or PENDING.
2. MEDICATION RECONCILIATION: Compare admission and discharge medications. You must identify any additions, discontinuations, or dosage changes. If a change does not have a documented clinical reason in the notes, you MUST flag it for clinician reconciliation.
3. CONFLICT DETECTION: If different notes disagree (e.g. conflicting discharge dates, contradictory diagnoses), you MUST explicitly flag this conflict.
4. LAB INVESTIGATION: Identify any lab results that are mentioned as pending or are missing.
5. DRUG INTERACTIONS: If you see potential interacting medications (e.g. Lisinopril + Spironolactone, Warfarin + Amiodarone), you must call the lookup_drug_interactions tool to check them.

Available Tools:
- 'list_patient_files': Lists all source note PDF filenames for the patient. (Call this first to discover files).
- 'read_patient_note': Reads and returns the raw text of a specific file. Input: {{"file_path": "filename.pdf"}} (relative or absolute).
- 'lookup_drug_interactions': Checks a list of medications for safety concerns. Input: {{"medications": ["drug1", "drug2"]}}
- 'reconcile_medications': Compare admission vs discharge list. Input: {{"admission_meds": [...], "discharge_meds": [...]}}
- 'flag_conflict_or_safety': Flags a conflict, discrepancy, or safety hazard for review. Input: {{"issue": "Description of conflict"}}
- 'compile_discharge_summary': Concludes the investigation when all facts are gathered, indicating that the structured discharge summary can be generated. Input: {{}}

CRITICAL ARGUMENT RULE:
For 'read_patient_note', the action_input MUST contain 'file_path' key set to the note's filename. E.g. {{"file_path": "admission_note.pdf"}}. NEVER leave action_input empty or {{}} when selecting 'read_patient_note'.

EXAMPLES OF ACTIONS:
1. To read admission note:
Action: "read_patient_note"
Action Input: {{"file_path": "admission_note.pdf"}}

2. To check drug interactions:
Action: "lookup_drug_interactions"
Action Input: {{"medications": ["Lisinopril", "Spironolactone"]}}

If you have collected all necessary demographics, dates, course, diagnoses, and reconciled the medications, or if you cannot find any more files, select 'compile_discharge_summary' to finalize.

Your iteration count is {iteration} of {max_iterations}. If you approach the limit, compile immediately based on what you have gathered, marking any gaps as MISSING.
"""

def get_planner_decision(state: AgentState) -> PlannerDecision:
    api_key = os.environ.get("GEMINI_API_KEY")
    if not api_key:
        logger.warning("GEMINI_API_KEY environment variable is not set. Planner may fail unless running in authenticated environment.")
    
    # Initialize the client. It will automatically load the API key from GEMINI_API_KEY or GOOGLE_API_KEY env.
    client = genai.Client()
    
    # Format history for prompt
    history_str = ""
    for entry in state.history:
        history_str += (
            f"Step {entry.step}:\n"
            f"  Thought: {entry.thought}\n"
            f"  Action: {entry.action}\n"
            f"  Input: {entry.action_input}\n"
            f"  Result: {entry.action_result}\n\n"
        )
    if not history_str:
        history_str = "No steps performed yet.\n"

    # Format extracted notes metadata
    read_notes_meta = ", ".join(state.extracted_notes.keys()) if state.extracted_notes else "None"
    
    # Format gathered variables
    vars_str = str(state.variables)
    
    # Build prompt
    prompt = f"""
=== PATIENT INFORMATION ===
Patient ID: {state.patient_id}
Patient Directory: {state.patient_dir}
Available Files: {state.source_files}
Files Read So Far: {read_notes_meta}

=== CURRENT INVESTIGATION PLAN ===
{state.plan}

=== GATHERED VARIABLES SO FAR ===
{vars_str}

=== FLAGGED CONFLICTS ===
{state.conflicts}

=== SAFETY & DRUG CONCERNS ===
{state.safety_escalations}

=== MISSING FIELDS ===
{state.missing_fields}

=== EXECUTION TRACE HISTORY ===
{history_str}

=== CLINICIAN PREFERENCES & MEMORIES (Part 2 feedback) ===
{state.learning_context or "No custom clinician preferences recorded yet."}

Based on the history and gathered variables, output your thought process, updated plan, and next action.
Remember, if you are done or near the iteration limit ({state.iteration}/{state.max_iterations}), call 'compile_discharge_summary'.
"""
    
    system_instruction = SYSTEM_PROMPT.format(
        iteration=state.iteration, 
        max_iterations=state.max_iterations
    )
    
    try:
        # Mock offline planner: deterministic file-driven workflow
        if MOCK_OFFLINE:
            # If no source files discovered yet, list them
            if not state.source_files:
                return PlannerDecision(
                    thought="Mock planner: listing patient files.",
                    plan=["list_patient_files"],
                    action="list_patient_files",
                    action_input={}
                )
            # Find next unread file
            unread = [f for f in state.source_files if f not in state.extracted_notes]
            if unread:
                return PlannerDecision(
                    thought=f"Mock planner: read next file {unread[0]}",
                    plan=["read_patient_note"],
                    action="read_patient_note",
                    action_input={"file_path": unread[0]}
                )
            # Otherwise finalize
            return PlannerDecision(
                thought="Mock planner: all files processed, compile summary.",
                plan=["compile_discharge_summary"],
                action="compile_discharge_summary",
                action_input={}
            )

        import time
        logger.info(f"Enforcing rate limit delay of {GEMINI_RATE_LIMIT_DELAY:.0f} seconds ({GEMINI_MODEL} RPM limit) before planner LLM call...")
        time.sleep(GEMINI_RATE_LIMIT_DELAY)
        
        def call_planner():
            return client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=get_clean_schema(PlannerDecision),
                    temperature=0.0,  # Force deterministic clinical planning
                ),
            )

        response = call_with_retry(call_planner)
        
        # Parse output into PlannerDecision
        decision = PlannerDecision.model_validate_json(response.text)
        return decision
        
    except Exception as e:
        logger.error(f"Planner API call failed: {e}")
        # Return fallback decision to gracefully handle LLM or connection errors
        return PlannerDecision(
            thought=f"Error occurred calling Gemini API: {str(e)}. Falling back to compile discharge summary to avoid crash.",
            plan=["Fallback compile due to LLM error"],
            action="compile_discharge_summary",
            action_input={}
        )
