import logging
import json
from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from google import genai
from google.genai import types

from state import AgentState, StateHistoryEntry
from schemas import MedicationChange, MedicationChangeType, PlannerDecision, get_clean_schema
import tools
from planner import get_planner_decision
from config import GEMINI_MODEL, GEMINI_RATE_LIMIT_DELAY, MOCK_OFFLINE
from rate_limiter import call_with_retry

logger = logging.getLogger("discharge_agent.agent")

class ExtractedNoteData(BaseModel):
    patient_name: Optional[str] = Field(None, description="Patient full name")
    date_of_birth: Optional[str] = Field(None, description="Date of birth")
    medical_record_number: Optional[str] = Field(None, description="MRN number")
    admission_date: Optional[str] = Field(None, description="Admission date")
    discharge_date: Optional[str] = Field(None, description="Discharge date")
    principal_diagnosis: Optional[str] = Field(None, description="Principal admission diagnosis")
    secondary_diagnoses: List[str] = Field(default_factory=list, description="List of secondary diagnoses")
    hospital_course: Optional[str] = Field(None, description="Hospital course text")
    procedures: List[str] = Field(default_factory=list, description="List of procedures performed")
    allergies: List[str] = Field(default_factory=list, description="List of allergies noted")
    admission_medications: List[str] = Field(default_factory=list, description="Medications patient was taking at admission")
    discharge_medications: List[str] = Field(default_factory=list, description="Medications patient is prescribed at discharge")
    discharge_condition: Optional[str] = Field(None, description="Condition at discharge")
    follow_up_instructions: Optional[str] = Field(None, description="Follow-up instructions")
    pending_labs: List[str] = Field(default_factory=list, description="Pending laboratory/pathology/imaging results")

class ReconciledMedication(BaseModel):
    medication_name: str
    change_type: MedicationChangeType
    dosage_before: str
    dosage_after: str
    reason: str
    needs_reconciliation: bool

class ReconciliationList(BaseModel):
    medications: List[ReconciledMedication]

def extract_clinical_data_from_note(note_text: str) -> ExtractedNoteData:
    """
    Calls Gemini to parse clinical variables from raw text of a clinical note.
    Does not invent anything; returns empty fields if not found.
    """
    client = genai.Client()
    prompt = f"""You are a clinical data extraction assistant.
Analyze the clinical note below and extract all structured fields.
Do NOT fabricate any details. If a field is not explicitly mentioned, leave it null or empty.

Note Text:
{note_text}
"""
    try:
        import time
        # Allow mock offline extraction from raw text when enabled
        if MOCK_OFFLINE or (GEMINI_MODEL and "mock" in GEMINI_MODEL.lower()):
            # Very small heuristic extraction for offline mode
            data = ExtractedNoteData()
            # attempt to find DOB and MRN
            import re
            m = re.search(r"DOB[:\s]+([0-9\-/]{6,10})", note_text)
            if m:
                data.date_of_birth = m.group(1)
            m2 = re.search(r"MRN[:\s]+(\w+)", note_text)
            if m2:
                data.medical_record_number = m2.group(1)
            # Extract simple lists like allergies
            if "allergy" in note_text.lower():
                data.allergies = ["See note: allergy mentioned"]
            return data
        logger.info(f"Enforcing rate limit delay of {GEMINI_RATE_LIMIT_DELAY:.0f} seconds ({GEMINI_MODEL} RPM limit) before extraction LLM call...")
        time.sleep(GEMINI_RATE_LIMIT_DELAY)
        def call_extract():
            return client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=get_clean_schema(ExtractedNoteData),
                    temperature=0.0,
                ),
            )
        response = call_with_retry(call_extract)
        return ExtractedNoteData.model_validate_json(response.text)
    except Exception as e:
        logger.error(f"Failed to extract clinical data: {e}")
        return ExtractedNoteData()

def merge_extracted_data(state: AgentState, data: ExtractedNoteData, file_name: str):
    """
    Merges clinical data extracted from a note into state.variables.
    Flags conflicts if string values differ between notes.
    """
    # Helper to merge string variable and flag conflicts
    def merge_str_field(field_name: str, new_val: Optional[str]):
        if not new_val or new_val.strip().upper() in ["", "NULL", "NONE", "UNKNOWN", "MISSING"]:
            return
        
        existing = state.variables.get(field_name)
        if existing:
            existing_val = existing.get("value")
            existing_src = existing.get("source")
            if existing_val and existing_val.strip().lower() != new_val.strip().lower():
                conflict_msg = f"Conflict in {field_name}: '{existing_val}' (found in {existing_src}) vs '{new_val}' (found in {file_name})"
                if conflict_msg not in state.conflicts:
                    state.conflicts.append(conflict_msg)
        else:
            state.variables[field_name] = {"value": new_val.strip(), "source": file_name}

    # Merge single values
    merge_str_field("patient_name", data.patient_name)
    merge_str_field("date_of_birth", data.date_of_birth)
    merge_str_field("medical_record_number", data.medical_record_number)
    merge_str_field("admission_date", data.admission_date)
    merge_str_field("discharge_date", data.discharge_date)
    merge_str_field("principal_diagnosis", data.principal_diagnosis)
    merge_str_field("hospital_course", data.hospital_course)
    merge_str_field("discharge_condition", data.discharge_condition)
    merge_str_field("follow_up_instructions", data.follow_up_instructions)

    # Helper to merge list values uniquely
    def merge_list_field(field_name: str, new_list: List[str]):
        if not new_list:
            return
        existing = state.variables.get(field_name, [])
        # We store lists as list of dicts to preserve source: {"value": val, "source": file_name}
        existing_vals = {item["value"].lower().strip(): item for item in existing}
        
        for val in new_list:
            clean_val = val.strip()
            if not clean_val:
                continue
            if clean_val.lower() not in existing_vals:
                existing.append({"value": clean_val, "source": file_name})
        state.variables[field_name] = existing

    merge_list_field("secondary_diagnoses", data.secondary_diagnoses)
    merge_list_field("procedures", data.procedures)
    merge_list_field("allergies", data.allergies)
    merge_list_field("admission_medications", data.admission_medications)
    merge_list_field("discharge_medications", data.discharge_medications)
    merge_list_field("pending_labs", data.pending_labs)

def reconcile_medications_with_notes(changes: List[Dict[str, Any]], notes_text: str) -> List[ReconciledMedication]:
    """
    Uses Gemini to read the full note text and search for clinical reasons for medication changes.
    Sets needs_reconciliation to True if no reason is documented.
    """
    if not changes:
        return []
        
    client = genai.Client()
    prompt = f"""You are a clinical pharmacist.
Review the following list of medication changes and the raw clinical notes text.
For each medication change, search the notes text to find a documented clinical reason (e.g. 'discontinued due to hyperkalemia', 'started for blood pressure control', etc.).
- If a reason is documented, write the reason and set 'needs_reconciliation' to false.
- If no reason is documented, write 'Missing - No documented reason found' and set 'needs_reconciliation' to true.

Medication Changes to reconcile:
{json.dumps(changes, indent=2)}

Raw Clinical Notes:
{notes_text}
"""
    try:
        import time
        # In mock/offline or mock model mode, skip LLM and return defaults
        if MOCK_OFFLINE or (GEMINI_MODEL and "mock" in GEMINI_MODEL.lower()):
            fallback_list = []
            for c in changes:
                fallback_list.append(ReconciledMedication(
                    medication_name=c.get("medication_name"),
                    change_type=c.get("change_type"),
                    dosage_before=c.get("dosage_before", "None"),
                    dosage_after=c.get("dosage_after", "None"),
                    reason=c.get("reason", "Missing - No documented reason found"),
                    needs_reconciliation=c.get("needs_reconciliation", True)
                ))
            return fallback_list
        logger.info(f"Enforcing rate limit delay of {GEMINI_RATE_LIMIT_DELAY:.0f} seconds ({GEMINI_MODEL} RPM limit) before medication reconciliation LLM call...")
        time.sleep(GEMINI_RATE_LIMIT_DELAY)
        def call_reconcile():
            return client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=get_clean_schema(ReconciliationList),
                    temperature=0.0,
                ),
            )
        response = call_with_retry(call_reconcile)
        res = ReconciliationList.model_validate_json(response.text)
        return res.medications
    except Exception as e:
        logger.error(f"Medication reconciliation with notes LLM call failed: {e}")
        # Return fallback with default needs_reconciliation flags
        fallback_list = []
        for c in changes:
            fallback_list.append(ReconciledMedication(
                medication_name=c["medication_name"],
                change_type=c["change_type"],
                dosage_before=c["dosage_before"],
                dosage_after=c["dosage_after"],
                reason=c["reason"],
                needs_reconciliation=c["needs_reconciliation"]
            ))
        return fallback_list

def run_agent_step(state: AgentState) -> AgentState:
    """
    Runs a single step of the agent: Planner -> Tool Execution -> State Update
    """
    state.iteration += 1
    logger.info(f"--- Iteration {state.iteration} / {state.max_iterations} for patient {state.patient_id} ---")
    
    # 1. Get planner decision
    decision = get_planner_decision(state)
    logger.info(f"Thought: {decision.thought}")
    logger.info(f"Action: {decision.action} with input {decision.action_input}")
    
    action = decision.action
    action_input = decision.action_input
    
    # Update active plan in state
    state.plan = decision.plan
    
    # 2. Execute action
    action_result = ""
    try:
        if action == "compile_discharge_summary":
            state.is_complete = True
            action_result = "Investigation completed. Triggering structured discharge summary draft compilation."
            
        elif action == "list_patient_files":
            files = tools.list_patient_files(state.patient_dir)
            state.source_files = files
            action_result = f"Found files: {files}"
            
        elif action == "read_patient_note":
            file_name = action_input.get("file_path") or action_input.get("file_name")
            
            # --- DETERMINISTIC FALLBACK ---
            # If the LLM chose read_patient_note but didn't populate file_path,
            # auto-select the next unread file from source_files. This prevents
            # an infinite empty-dict loop while preserving the agent's intent.
            if not file_name:
                unread = [f for f in state.source_files if f not in state.extracted_notes]
                if unread:
                    file_name = unread[0]
                    logger.warning(
                        f"LLM returned empty action_input for read_patient_note. "
                        f"Auto-selecting next unread file: '{file_name}'"
                    )
                else:
                    # All files already read — steer agent to finish
                    action_result = (
                        "All available patient files have already been read. "
                        "Please call compile_discharge_summary to finalize."
                    )
                    file_name = None  # skip the read block below

            if file_name:
                if file_name in state.extracted_notes:
                    action_result = f"WARNING: Note '{file_name}' has already been read."
                else:
                    note_text = tools.read_patient_note(state.patient_dir, file_name)
                    state.extracted_notes[file_name] = note_text
                    
                    if note_text.startswith("ERROR") or note_text.startswith("WARNING"):
                        action_result = f"Tool Failure: {note_text}"
                    else:
                        # Extract clinical details and merge into state
                        extracted = extract_clinical_data_from_note(note_text)
                        merge_extracted_data(state, extracted, file_name)
                        action_result = (
                            f"Successfully read '{file_name}' and extracted clinical parameters."
                        )
                        
        elif action == "lookup_drug_interactions":
            medications = action_input.get("medications", [])
            if not medications:
                # Grab discharge meds from state if input not provided
                discharge_meds_dicts = state.variables.get("discharge_medications", [])
                medications = [m["value"] for m in discharge_meds_dicts]
            
            if not medications:
                action_result = "No medications found to check."
            else:
                warnings = tools.lookup_drug_interactions(medications)
                # Log any warnings into state.safety_escalations if they are clinical risks
                for w in warnings:
                    if w.startswith("CRITICAL") or w.startswith("WARNING"):
                        if w not in state.safety_escalations:
                            state.safety_escalations.append(w)
                action_result = f"Interactions lookup completed: {warnings}"
                
        elif action == "reconcile_medications":
            admission_meds_dicts = state.variables.get("admission_medications", [])
            discharge_meds_dicts = state.variables.get("discharge_medications", [])
            
            admission_meds = [m["value"] for m in admission_meds_dicts]
            discharge_meds = [m["value"] for m in discharge_meds_dicts]
            
            raw_changes = tools.reconcile_medications(admission_meds, discharge_meds)
            
            # Combine all clinical notes text for context
            full_notes_text = "\n\n".join(state.extracted_notes.values())
            
            # Use LLM to reconcile with reasons
            reconciled = reconcile_medications_with_notes(raw_changes, full_notes_text)
            
            # Convert to dictionary schemas to save in variables
            reconciled_dicts = []
            for r in reconciled:
                reconciled_dicts.append(r.model_dump())
                # If needs reconciliation, flag it
                if r.needs_reconciliation:
                    med_flag = f"Unreconciled medication change: {r.medication_name} ({r.change_type.value}) - {r.reason}"
                    if med_flag not in state.safety_escalations:
                        state.safety_escalations.append(med_flag)
            
            state.variables["medication_reconciliation"] = reconciled_dicts
            action_result = f"Successfully reconciled medications: {len(reconciled_dicts)} items mapped."
            
        elif action == "flag_conflict_or_safety":
            issue = action_input.get("issue")
            if not issue:
                action_result = "ERROR: Missing 'issue' argument."
            else:
                res = tools.flag_conflict_or_safety(issue)
                if "conflict" in issue.lower() or "discrepancy" in issue.lower():
                    if issue not in state.conflicts:
                        state.conflicts.append(issue)
                else:
                    if issue not in state.safety_escalations:
                        state.safety_escalations.append(issue)
                action_result = res
        else:
            action_result = f"ERROR: Tool '{action}' not recognized by the agent system."
            logger.error(action_result)
            
    except Exception as e:
        action_result = f"CRITICAL TOOL RUNTIME ERROR: {str(e)}"
        logger.exception(f"Exception during tool run: {action}")
        
    # 3. Log history entry
    entry = StateHistoryEntry(
        step=state.iteration,
        thought=decision.thought,
        action=action,
        action_input=str(action_input),
        action_result=action_result
    )
    state.history.append(entry)
    
    # 4. Check limit
    if state.iteration >= state.max_iterations and not state.is_complete:
        logger.warning(f"Forcing execution end: Hit maximum iteration limit of {state.max_iterations}.")
        state.is_complete = True
        state.history.append(StateHistoryEntry(
            step=state.iteration + 1,
            thought="Iteration limit reached. Forcing compilation of current state.",
            action="compile_discharge_summary",
            action_input="{}",
            action_result="Forced compilation triggered due to step cap limit."
        ))

    return state

def run_agent_loop(state: AgentState) -> AgentState:
    """
    Executes the agent loop continuously until completion or error.
    """
    while not state.is_complete:
        state = run_agent_step(state)
    return state
