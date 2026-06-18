from enum import Enum
from typing import List, Optional, Dict, Any
from pydantic import BaseModel, Field

class MedicationChangeType(str, Enum):
    ADDED = "ADDED"
    STOPPED = "STOPPED"
    DOSAGE_CHANGED = "DOSAGE_CHANGED"
    UNCHANGED = "UNCHANGED"

class MedicationChange(BaseModel):
    medication_name: str = Field(
        ..., 
        description="Name of the medication"
    )
    change_type: MedicationChangeType = Field(
        ..., 
        description="Type of change: ADDED, STOPPED, DOSAGE_CHANGED, or UNCHANGED"
    )
    dosage_before: str = Field(
        "None", 
        description="Dosage at admission, or 'None' if it was not prescribed"
    )
    dosage_after: str = Field(
        "None", 
        description="Dosage at discharge, or 'None' if it was discontinued"
    )
    reason: str = Field(
        "Missing - No documented reason found", 
        description="Documented reason for the medication change, or 'Missing - No documented reason found' if unexplained"
    )
    needs_reconciliation: bool = Field(
        False, 
        description="Set to True if the medication was added, stopped, or changed with no stated reason, flagging it for clinician reconciliation"
    )

class PatientDemographics(BaseModel):
    patient_name: str = Field(
        "MISSING", 
        description="Full name of the patient, or 'MISSING' if not found"
    )
    date_of_birth: str = Field(
        "MISSING", 
        description="Date of birth of the patient, or 'MISSING' if not found"
    )
    medical_record_number: str = Field(
        "MISSING", 
        description="Medical Record Number (MRN), or 'MISSING' if not found"
    )
    admission_date: str = Field(
        "MISSING", 
        description="Admission date, or 'MISSING' if not found"
    )
    discharge_date: str = Field(
        "MISSING", 
        description="Discharge date, or 'MISSING' if not found"
    )

class DischargeSummary(BaseModel):
    demographics: PatientDemographics = Field(
        default_factory=PatientDemographics, 
        description="Patient demographic information"
    )
    principal_diagnosis: str = Field(
        "MISSING", 
        description="The primary diagnosis responsible for the admission, or 'MISSING' if not found"
    )
    secondary_diagnoses: List[str] = Field(
        default_factory=list, 
        description="Secondary/subsidiary diagnoses active during the hospital stay"
    )
    hospital_course: str = Field(
        "MISSING", 
        description="Detailed chronological summary of the hospital course, treatment, and progress, or 'MISSING' if not found"
    )
    procedures: List[str] = Field(
        default_factory=list, 
        description="Procedures performed during the hospital stay (e.g. surgeries, intubation, imaging)"
    )
    allergies: List[str] = Field(
        default_factory=lambda: ["MISSING"], 
        description="Known drug and environmental allergies, or ['MISSING'] / ['NKDA']"
    )
    admission_medications: List[str] = Field(
        default_factory=list, 
        description="List of medications patient was taking on admission"
    )
    discharge_medications: List[str] = Field(
        default_factory=list, 
        description="List of medications prescribed to patient at discharge"
    )
    medication_changes: List[MedicationChange] = Field(
        default_factory=list, 
        description="Reconciliation list of all medication changes between admission and discharge"
    )
    pending_lab_results: List[str] = Field(
        default_factory=list, 
        description="Lab orders, imaging, or pathology results that are noted as pending or incomplete"
    )
    discharge_condition: str = Field(
        "MISSING", 
        description="Patient's condition at discharge (e.g., Stable, Guarded, Improved), or 'MISSING' if not found"
    )
    follow_up_instructions: str = Field(
        "MISSING", 
        description="Clear instructions for post-discharge appointments, warning signs, and care, or 'MISSING'"
    )
    flagged_conflicts: List[str] = Field(
        default_factory=list, 
        description="Any direct conflicts found between source notes (e.g., different discharge dates, contradictory diagnoses)"
    )
    safety_escalations: List[str] = Field(
        default_factory=list, 
        description="High-priority clinical safety concerns or major drug interactions flagged for immediate attention"
    )
    missing_fields: List[str] = Field(
        default_factory=list, 
        description="A list of any required clinical fields that were missing or pending in the source notes"
    )

class PlannerDecision(BaseModel):
    thought: str = Field(
        ..., 
        description="Internal thinking process: analyze history, identify gaps, reconcile conflicts, evaluate safety concerns, and decide next action."
    )
    plan: List[str] = Field(
        ..., 
        description="The updated list of logical clinical investigation steps remaining to complete the task."
    )
    action: str = Field(
        ..., 
        description="The tool to run: 'list_patient_files', 'read_patient_note', 'lookup_drug_interactions', 'reconcile_medications', 'flag_conflict_or_safety', or 'compile_discharge_summary'."
    )
    action_input: Dict[str, Any] = Field(
        default_factory=dict, 
        description="Key-value arguments for the selected tool. E.g., for 'read_patient_note', MUST be {'file_path': 'admission_note.pdf'} (using the filename). For 'lookup_drug_interactions', MUST be {'medications': ['Aspirin', 'Lisinopril']}. For 'flag_conflict_or_safety', MUST be {'issue': 'Description of conflict'}. Keep empty {} for tools with no inputs."
    )

def get_clean_schema(model) -> dict:
    """
    Generates a JSON schema from a Pydantic model and recursively strips
    the 'additionalProperties' key to be compatible with Gemini Developer API.
    """
    schema = model.model_json_schema()
    
    def strip_props(d):
        if not isinstance(d, dict):
            return d
        d.pop("additionalProperties", None)
        for k, v in list(d.items()):
            if isinstance(v, dict):
                d[k] = strip_props(v)
            elif isinstance(v, list):
                d[k] = [strip_props(item) if isinstance(item, dict) else item for item in v]
        return d
        
    return strip_props(schema)
