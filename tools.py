import os
import glob
import logging
from extractor import extract_text_from_pdf

logger = logging.getLogger("discharge_agent.tools")

def list_patient_files(patient_dir: str) -> list[str]:
    """
    Lists all PDF files in the patient's directory.
    """
    if not os.path.exists(patient_dir):
        logger.error(f"Directory not found: {patient_dir}")
        return []
    pdfs = glob.glob(os.path.join(patient_dir, "*.pdf"))
    return sorted([os.path.basename(p) for p in pdfs])

def read_patient_note(patient_dir: str, file_name: str) -> str:
    """
    Extracts text from a specific PDF note in the patient's directory.
    """
    file_path = os.path.join(patient_dir, file_name)
    logger.info(f"Reading patient note: {file_path}")
    return extract_text_from_pdf(file_path)

def lookup_drug_interactions(medications: list[str]) -> list[str]:
    """
    Looks up high-risk drug-drug interactions in a clinical reference.
    Supported interactions:
    1. Amiodarone + Warfarin (Amiodarone increases warfarin levels, high bleeding risk)
    2. Lisinopril + Spironolactone (hyperkalemia risk)
    3. Metformin + Contrast Dye (lactic acidosis risk)
    4. Potassium Chloride + Spironolactone (severe hyperkalemia)
    5. Potassium Chloride + Lisinopril (severe hyperkalemia)
    """
    logger.info(f"Looking up drug interactions for: {medications}")
    normalized = [m.lower().strip() for m in medications]
    warnings = []

    def has_drug(name):
        return any(name in med for med in normalized)

    # Check 1: Amiodarone + Warfarin
    if has_drug("amiodarone") and (has_drug("warfarin") or has_drug("coumadin")):
        warnings.append(
            "CRITICAL: Amiodarone + Warfarin. Amiodarone increases warfarin concentration and bleeding risk. "
            "Monitor INR and reduce warfarin dose by 30-50%."
        )
    # Check 2: Lisinopril + Spironolactone
    if (has_drug("lisinopril") or has_drug("zestril")) and (has_drug("spironolactone") or has_drug("aldactone")):
        warnings.append(
            "WARNING: Lisinopril + Spironolactone. Risk of hyperkalemia. "
            "Monitor potassium levels and renal function closely."
        )
    # Check 3: Metformin + Contrast Dye
    if (has_drug("metformin") or has_drug("glucophage")) and (has_drug("contrast") or has_drug("dye") or has_drug("iodinated")):
        warnings.append(
            "WARNING: Metformin + Contrast Dye. Risk of lactic acidosis. "
            "Hold Metformin prior to procedure and for 48 hours post-procedure; restart only when renal function is verified."
        )
    # Check 4: Potassium + Spironolactone
    if has_drug("potassium") and (has_drug("spironolactone") or has_drug("aldactone")):
        warnings.append(
            "CRITICAL: Potassium Chloride + Spironolactone. High risk of severe hyperkalemia. "
            "Avoid co-administration."
        )
    # Check 5: Potassium + Lisinopril
    if has_drug("potassium") and (has_drug("lisinopril") or has_drug("zestril")):
        warnings.append(
            "CRITICAL: Potassium Chloride + Lisinopril. High risk of severe hyperkalemia. "
            "Avoid co-administration unless patient is verified hypokalemic and monitored closely."
        )

    if not warnings:
        return ["No major drug interactions found for the checked medications."]
    return warnings

def _extract_base_drug_name(medication_str: str) -> str:
    """
    Helper to extract the base drug name (usually the first word) from a medication string.
    E.g. "Lisinopril 10mg daily" -> "lisinopril"
    """
    clean = medication_str.lower().strip()
    words = clean.split()
    if not words:
        return ""
    # Filter out common prefix words if any, but usually the first word is the drug name
    return words[0]

def reconcile_medications(admission_meds: list[str], discharge_meds: list[str]) -> list[dict]:
    """
    Reconciles admission vs discharge medications.
    Returns list of changes with structure:
    {
      "medication_name": str,
      "change_type": "ADDED" | "STOPPED" | "DOSAGE_CHANGED" | "UNCHANGED",
      "dosage_before": str,
      "dosage_after": str,
      "reason": str (default "Missing - No documented reason found"),
      "needs_reconciliation": bool
    }
    """
    logger.info(f"Reconciling medications: Admission={admission_meds}, Discharge={discharge_meds}")
    
    adm_map = {_extract_base_drug_name(m): m for m in admission_meds if _extract_base_drug_name(m)}
    dis_map = {_extract_base_drug_name(m): m for m in discharge_meds if _extract_base_drug_name(m)}
    
    changes = []
    processed_base_names = set()

    # Check for stopped or changed admission medications
    for base_name, adm_full in adm_map.items():
        processed_base_names.add(base_name)
        if base_name not in dis_map:
            # Stopped drug
            changes.append({
                "medication_name": adm_full.split()[0].capitalize() if adm_full else base_name.capitalize(),
                "change_type": "STOPPED",
                "dosage_before": adm_full,
                "dosage_after": "None",
                "reason": "Missing - No documented reason found",
                "needs_reconciliation": True  # Flag stopped medications for review
            })
        else:
            dis_full = dis_map[base_name]
            # Compare the full string to detect dosage/frequency changes
            if adm_full.lower() != dis_full.lower():
                # Dosage changed
                changes.append({
                    "medication_name": dis_full.split()[0].capitalize(),
                    "change_type": "DOSAGE_CHANGED",
                    "dosage_before": adm_full,
                    "dosage_after": dis_full,
                    "reason": "Missing - No documented reason found",
                    "needs_reconciliation": True
                })
            else:
                # Unchanged
                changes.append({
                    "medication_name": dis_full.split()[0].capitalize(),
                    "change_type": "UNCHANGED",
                    "dosage_before": adm_full,
                    "dosage_after": dis_full,
                    "reason": "Unchanged",
                    "needs_reconciliation": False
                })

    # Check for added discharge medications
    for base_name, dis_full in dis_map.items():
        if base_name in processed_base_names:
            continue
        # Added drug
        changes.append({
            "medication_name": dis_full.split()[0].capitalize(),
            "change_type": "ADDED",
            "dosage_before": "None",
            "dosage_after": dis_full,
            "reason": "Missing - No documented reason found",
            "needs_reconciliation": True
        })

    return changes

def flag_conflict_or_safety(issue: str) -> str:
    """
    Logs and registers a clinical conflict or safety hazard in the system.
    """
    logger.warning(f"CLINICAL SAFETY ESCALATION FLAGGED: {issue}")
    return f"SUCCESS: Issue logged and flagged for clinician review: '{issue}'"
