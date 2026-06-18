import os
import argparse
import json
import logging
import config
from state import AgentState
from agent import run_agent_loop
from generator import generate_structured_discharge_summary
from logger import write_trace_logs

logger = logging.getLogger("discharge_agent.main")

def save_discharge_summary_files(summary, output_dir: str, patient_id: str) -> tuple[str, str]:
    """
    Saves the final discharge summary as JSON and Markdown clinician draft.
    Avoids backslash-in-fstring compatibility issues.
    """
    os.makedirs(output_dir, exist_ok=True)
    json_path = os.path.join(output_dir, f"draft_{patient_id}.json")
    md_path = os.path.join(output_dir, f"draft_{patient_id}.md")
    
    # Save raw structured JSON
    with open(json_path, "w", encoding="utf-8") as f:
        json.dump(summary.model_dump(), f, indent=2, ensure_ascii=False)
        
    # Standardize list formatting compatible with Python 3.11 (no backslashes inside f-string braces)
    sec_diag_str = "\n".join(f"- {d}" for d in summary.secondary_diagnoses) if summary.secondary_diagnoses else "- None documented"
    proc_str = "\n".join(f"- {p}" for p in summary.procedures) if summary.procedures else "- None documented"
    allergy_str = "\n".join(f"- {a}" for a in summary.allergies) if summary.allergies else "- None documented"
    discharge_meds_str = "\n".join(f"- {m}" for m in summary.discharge_medications) if summary.discharge_medications else "- None prescribed"
    pending_labs_str = "\n".join(f"- {l}" for l in summary.pending_lab_results) if summary.pending_lab_results else "- None pending"
    
    # Save readable Markdown clinician review report
    md_content = f"""# CLINICIAN REVIEW DRAFT: DISCHARGE SUMMARY

> [!WARNING]
> **CRITICAL CLINICAL NOTICE**: This is an AI-generated clinician-review draft. It MUST be audited, edited, and approved by a licensed healthcare professional before clinical use.

## Patient Demographics
- **Patient Name**: {summary.demographics.patient_name}
- **Date of Birth**: {summary.demographics.date_of_birth}
- **Medical Record Number (MRN)**: {summary.demographics.medical_record_number}
- **Admission Date**: {summary.demographics.admission_date}
- **Discharge Date**: {summary.demographics.discharge_date}

## Diagnosis & Hospital Stay
### Principal Diagnosis
- {summary.principal_diagnosis}

### Secondary Diagnoses
{sec_diag_str}

### Hospital Course
{summary.hospital_course}

### Procedures Performed
{proc_str}

### Allergies
{allergy_str}

### Condition at Discharge
- {summary.discharge_condition}

## Medications
### Discharge Medications
{discharge_meds_str}

### Medication Reconciliation (Admission vs. Discharge Changes)
| Medication | Change Type | Admission Dosage | Discharge Dosage | Documented Reason | Requires Action? |
| :--- | :--- | :--- | :--- | :--- | :--- |
"""
    for c in summary.medication_changes:
        action_flag = "⚠️ REVIEW" if c.needs_reconciliation else "✅ Passed"
        change_label = c.change_type.value if hasattr(c.change_type, "value") else str(c.change_type)
        md_content += f"| {c.medication_name} | {change_label} | {c.dosage_before} | {c.dosage_after} | {c.reason} | {action_flag} |\n"
        
    md_content += f"""
## Diagnostics & Future Care
### Pending Lab / Test Results
{pending_labs_str}

### Post-Discharge Follow-up Instructions
{summary.follow_up_instructions}

---

## 🔍 Clinician Safety & Observability Audits
### Flagged Notes Conflicts
"""
    if summary.flagged_conflicts:
        for c in summary.flagged_conflicts:
            md_content += f"- ⚠️ **CONFLICT**: {c}\n"
    else:
        md_content += "- No conflicts identified between source documents.\n"
        
    md_content += "\n### Flagged Clinical Safety Escalations\n"
    if summary.safety_escalations:
        for s in summary.safety_escalations:
            md_content += f"- 🚨 **SAFETY FLAG**: {s}\n"
    else:
        md_content += "- No safety concerns flagged.\n"
        
    md_content += "\n### Missing/Pending Fields Requiring Verification\n"
    if summary.missing_fields:
        for m in summary.missing_fields:
            md_content += f"- 🔍 **MISSING/PENDING**: {m}\n"
    else:
        md_content += "- All standard clinical fields successfully completed from source documentation.\n"
        
    with open(md_path, "w", encoding="utf-8") as f:
        f.write(md_content)
        
    return json_path, md_path

def main():
    parser = argparse.ArgumentParser(description="Clinical Agentic AI system for generating structured Patient Discharge Summaries.")
    parser.add_argument("--patient-dir", "-p", type=str, help="Directory containing patient PDF notes.")
    parser.add_argument("--output-dir", "-o", type=str, default="output", help="Directory where draft summaries and traces will be saved.")
    parser.add_argument("--patient-id", "-id", type=str, help="Patient identifier (defaults to folder name).")
    parser.add_argument("--max-steps", "-s", type=int, default=15, help="Hard ceiling for agent iterations.")
    parser.add_argument("--learning-loop", "-l", action="store_true", help="Run simulated clinician learning loop evaluation.")
    parser.add_argument("--offline", action="store_true", help="Run in offline/mock mode bypassing external LLM calls.")
    
    args = parser.parse_args()
    
    if args.learning_loop:
        # Import learning evaluation runner dynamically to avoid circular references or early errors
        print("Starting simulated clinician review learning loop evaluation (Part 2)...")
        try:
            from learning.eval import run_evaluation
            run_evaluation()
        except Exception as e:
            logger.exception(f"Error during learning loop evaluation: {e}")
        return
        
    if not args.patient_dir:
        parser.error("--patient-dir is required when not running the learning evaluation.")
        
    # Allow overriding offline mode via CLI flag
    if getattr(args, "offline", False):
        config.MOCK_OFFLINE = True
        logger.warning("CLI override: MOCK_OFFLINE enabled. Running without external LLM calls.")

    if not config.MOCK_OFFLINE:
        if not config.validate_environment():
            return
    else:
        logger.warning("MOCK_OFFLINE is enabled: skipping Gemini API key validation and running without external LLM calls.")
        
    patient_dir = os.path.abspath(args.patient_dir)
    patient_id = args.patient_id or os.path.basename(args.patient_dir.rstrip("\\/"))
    output_dir = os.path.abspath(args.output_dir)
    
    logger.info(f"Processing patient note PDFs in directory: {patient_dir}")
    
    # Initialize Agent State
    state = AgentState(
        patient_id=patient_id,
        patient_dir=patient_dir,
        max_iterations=args.max_steps
    )
    
    # Load past preference memories from the learning module if available
    try:
        from learning.memory import ClinicianMemoryStore
        memory_store = ClinicianMemoryStore()
        preferences = memory_store.get_preference_prompt()
        state.learning_context = preferences
        if preferences:
            logger.info("Loaded custom clinician guidelines from correction memory.")
    except Exception as e:
        logger.debug(f"Could not load preference memories: {e}")

    # Run the Agent Loop (Reasoning + Tools)
    logger.info("Starting clinical agent loop...")
    final_state = run_agent_loop(state)
    logger.info("Clinical investigation complete.")
    
    # Generate the structured discharge summary
    logger.info("Compiling structured discharge summary draft...")
    summary = generate_structured_discharge_summary(final_state)
    final_state.final_draft = summary
    
    # Save outputs
    json_path, md_path = save_discharge_summary_files(summary, output_dir, patient_id)
    json_trace, md_trace = write_trace_logs(final_state, output_dir)
    
    has_error = any(
        flag for flag in summary.missing_fields if flag.startswith("Summary generation failed:")
    ) or summary.principal_diagnosis == "ERROR"
    print("\n" + "="*60)
    if has_error:
        print("DISCHARGE SUMMARY GENERATION COMPLETED WITH WARNINGS")
    else:
        print("DISCHARGE SUMMARY GENERATION COMPLETED SUCCESSFULLY")
    print("="*60)
    print(f"Demographics extracted: MRN={summary.demographics.medical_record_number}, DOB={summary.demographics.date_of_birth}")
    print(f"Conflicts Flagged: {len(summary.flagged_conflicts)}")
    print(f"Safety Warnings: {len(summary.safety_escalations)}")
    print(f"Missing Fields Flagged: {len(summary.missing_fields)}")
    print("-"*60)
    print(f"Markdown Draft Summary: {md_path}")
    print(f"Structured JSON Draft:   {json_path}")
    print(f"Readable Trace Log:      {md_trace}")
    print(f"Structured JSON Trace:   {json_trace}")
    print("="*60 + "\n")

if __name__ == "__main__":
    main()
