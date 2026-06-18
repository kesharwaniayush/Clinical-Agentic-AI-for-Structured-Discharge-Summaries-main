import os
import logging
from google import genai
from google.genai import types
from state import AgentState
from schemas import DischargeSummary, get_clean_schema
from config import GEMINI_MODEL, GEMINI_RATE_LIMIT_DELAY, MOCK_OFFLINE
from rate_limiter import call_with_retry

logger = logging.getLogger("discharge_agent.generator")

def generate_structured_discharge_summary(state: AgentState) -> DischargeSummary:
    """
    Synthesizes the final clinician-review discharge summary draft.
    Uses Gemini 2.5 Flash to structured JSON, validating it against the DischargeSummary schema.
    Ensure strict mapping of missing fields and clinical conflicts.
    """
    client = genai.Client()
    
    # Combine notes text
    notes_combined = ""
    for file_name, text in state.extracted_notes.items():
        notes_combined += f"=== CLINICAL NOTE SOURCE: {file_name} ===\n{text}\n\n"
        
    # Format gathered variables
    vars_str = str(state.variables)
    
    # Medication reconciliation list
    med_rec_list = state.variables.get("medication_reconciliation", [])
    
    prompt = f"""You are a Lead Clinical Coding Specialist.
Your task is to compile a formal, structured clinical Discharge Summary Draft for clinician review.

CRITICAL clinical safety guidelines:
1. CLINICIAN REVIEW ONLY: The output is ALWAYS a draft for clinician review, never an auto-finalized medical record.
2. NO FABRICATION: Do NOT invent or guess any details (dates, names, MRNs, diagnoses, doses). If a required field cannot be proven by the notes, you MUST write "MISSING" or mark it as "PENDING" in the schema.
3. ALLERGIES: List all allergies. If not mentioned in notes, specify ["MISSING"]. If documented as no allergies, write ["NKDA"].
4. RECONCILED MEDICATIONS: Populate the medication changes list from the reconciled medication list. Make sure to identify additions, stops, and dosage changes with their documented reasons.
5. CONFLICTS: Gather any and all conflicting information found across different notes (e.g. conflicting discharge dates, different diagnoses in different notes) and add to flagged_conflicts.
6. SAFETY CONCERNS: Gather drug interactions and unexplained medication changes and add to safety_escalations.
7. CLINICIAN PREFERENCES: Respect and apply all the custom clinician preference guidelines below.

=== EXTRACTED VARIABLES ===
{vars_str}

=== RECONCILED MEDICATION CHANGES ===
{med_rec_list}

=== FLAGGED CONFLICTS ===
{state.conflicts}

=== SAFETY & DRUG CONCERNS ===
{state.safety_escalations}

=== RAW NOTES EXTRACTED TEXT ===
{notes_combined}

=== CLINICIAN PREFERENCES & MEMORIES ===
{state.learning_context or "No custom clinician preferences recorded yet."}
"""

    system_instruction = """You are a precise clinical synthesis model. You generate a verified, structured Discharge Summary JSON document matching the Pydantic schema.
You NEVER invent clinical facts. Any field that cannot be proven by the provided notes must be set to 'MISSING' or 'PENDING'."""

    try:
        import time
        # If offline mock mode is enabled, build deterministic summary without LLM
        if MOCK_OFFLINE or (GEMINI_MODEL and "mock" in GEMINI_MODEL.lower()):
            logger.info("MOCK_OFFLINE enabled: building discharge summary from state without LLM.")
            return build_fallback_summary(state, error=None)
        logger.info(f"Enforcing rate limit delay of {GEMINI_RATE_LIMIT_DELAY:.0f} seconds ({GEMINI_MODEL} RPM limit) before summary compilation LLM call...")
        time.sleep(GEMINI_RATE_LIMIT_DELAY)
        def call_summary():
            return client.models.generate_content(
                model=GEMINI_MODEL,
                contents=prompt,
                config=types.GenerateContentConfig(
                    system_instruction=system_instruction,
                    response_mime_type="application/json",
                    response_schema=get_clean_schema(DischargeSummary),
                    temperature=0.0,  # Ensure absolute consistency and determinism
                ),
            )
        response = call_with_retry(call_summary)
        
        summary = DischargeSummary.model_validate_json(response.text)
        
        # Double check demographics & principal diagnosis to ensure they are listed as missing
        missing_fields = []
        if summary.demographics.patient_name.upper() in ["MISSING", "UNKNOWN", ""]:
            missing_fields.append("Patient Name")
        if summary.demographics.date_of_birth.upper() in ["MISSING", "UNKNOWN", ""]:
            missing_fields.append("Date of Birth")
        if summary.demographics.medical_record_number.upper() in ["MISSING", "UNKNOWN", ""]:
            missing_fields.append("Medical Record Number (MRN)")
        if summary.demographics.admission_date.upper() in ["MISSING", "UNKNOWN", ""]:
            missing_fields.append("Admission Date")
        if summary.demographics.discharge_date.upper() in ["MISSING", "UNKNOWN", ""]:
            missing_fields.append("Discharge Date")
        if summary.principal_diagnosis.upper() in ["MISSING", "UNKNOWN", ""]:
            missing_fields.append("Principal Diagnosis")
        if summary.hospital_course.upper() in ["MISSING", "UNKNOWN", ""]:
            missing_fields.append("Hospital Course")
        if not summary.allergies or "MISSING" in [a.upper() for a in summary.allergies]:
            missing_fields.append("Allergies")
            
        # Merge lists
        summary.missing_fields = sorted(list(set(summary.missing_fields + missing_fields)))
        
        # Pull conflicts and safety concerns from state if missing from summary
        for c in state.conflicts:
            if c not in summary.flagged_conflicts:
                summary.flagged_conflicts.append(c)
        for s in state.safety_escalations:
            if s not in summary.safety_escalations:
                summary.safety_escalations.append(s)
                
        return summary
        
    except Exception as e:
        logger.error(f"Structured summary compilation failed: {e}")
        return build_fallback_summary(state, error=str(e))


def build_fallback_summary(state: AgentState, error: str) -> DischargeSummary:
    """Build a deterministic fallback summary draft from extracted state when Gemini fails."""
    demographics = state.variables.get("patient_name", {}).get("value", "MISSING")
    return DischargeSummary(
        demographics={
            "patient_name": state.variables.get("patient_name", {}).get("value", "MISSING"),
            "date_of_birth": state.variables.get("date_of_birth", {}).get("value", "MISSING"),
            "medical_record_number": state.variables.get("medical_record_number", {}).get("value", "MISSING"),
            "admission_date": state.variables.get("admission_date", {}).get("value", "MISSING"),
            "discharge_date": state.variables.get("discharge_date", {}).get("value", "MISSING"),
        },
        principal_diagnosis=state.variables.get("principal_diagnosis", {}).get("value", "MISSING"),
        secondary_diagnoses=[item["value"] for item in state.variables.get("secondary_diagnoses", [])],
        hospital_course=state.variables.get("hospital_course", {}).get("value", "MISSING"),
        procedures=[item["value"] for item in state.variables.get("procedures", [])],
        allergies=[item["value"] for item in state.variables.get("allergies", [])] or ["MISSING"],
        admission_medications=[item["value"] for item in state.variables.get("admission_medications", [])],
        discharge_medications=[item["value"] for item in state.variables.get("discharge_medications", [])],
        medication_changes=state.variables.get("medication_reconciliation", []),
        pending_lab_results=[item["value"] for item in state.variables.get("pending_labs", [])],
        discharge_condition=state.variables.get("discharge_condition", {}).get("value", "MISSING"),
        follow_up_instructions=state.variables.get("follow_up_instructions", {}).get("value", "MISSING"),
        flagged_conflicts=state.conflicts,
        safety_escalations=state.safety_escalations,
        missing_fields=sorted(list(set(state.missing_fields + ["Summary generation failed: " + error]))),
    )
