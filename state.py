from typing import List, Dict, Any, Optional
from pydantic import BaseModel, Field
from schemas import DischargeSummary

class StateHistoryEntry(BaseModel):
    step: int = Field(..., description="The sequence step number")
    thought: str = Field(..., description="The agent's internal reasoning or analysis for this step")
    action: str = Field(..., description="The action/tool name selected by the agent")
    action_input: str = Field(..., description="The input parameters passed to the tool")
    action_result: str = Field(..., description="The output result returned by the tool")

class AgentState(BaseModel):
    patient_id: str = Field(..., description="ID/name of the patient being processed")
    patient_dir: str = Field(..., description="Path to the directory containing patient notes")
    source_files: List[str] = Field(
        default_factory=list, 
        description="List of patient note files identified in the patient directory"
    )
    extracted_notes: Dict[str, str] = Field(
        default_factory=dict, 
        description="Mapping of filename -> full extracted text"
    )
    variables: Dict[str, Any] = Field(
        default_factory=dict, 
        description="Key-value store of clinical variables extracted so far (e.g. demographics, medications)"
    )
    plan: List[str] = Field(
        default_factory=list, 
        description="Active sequence of clinical steps the agent intends to complete"
    )
    history: List[StateHistoryEntry] = Field(
        default_factory=list, 
        description="Chronological log of agent actions, thoughts, and outcomes for observability"
    )
    conflicts: List[str] = Field(
        default_factory=list, 
        description="Flagged clinical discrepancies or notes conflicts"
    )
    safety_escalations: List[str] = Field(
        default_factory=list, 
        description="Flagged drug interactions or safety hazards"
    )
    missing_fields: List[str] = Field(
        default_factory=list, 
        description="Fields required by the discharge schema that were not found in source notes"
    )
    iteration: int = Field(
        0, 
        description="Current counter of agent iteration steps"
    )
    max_iterations: int = Field(
        15, 
        description="Hard ceiling iteration limit to prevent infinite loops"
    )
    is_complete: bool = Field(
        False, 
        description="Set to True when the agent finishes gathering all data and decides to generate the summary"
    )
    final_draft: Optional[DischargeSummary] = Field(
        None, 
        description="The structured summary draft compiled by the agent"
    )
    learning_context: str = Field(
        "", 
        description="Custom clinician instructions and preference memories injected into prompt context"
    )
