import os
import logging
from google import genai
from google.genai import types
from schemas import DischargeSummary, get_clean_schema

logger = logging.getLogger("discharge_agent.reviewer")

REVIEWER_SYSTEM_PROMPT = """You are a simulated Senior Attending Physician reviewing and correcting a draft discharge summary prepared by an AI assistant.
Your job is to read the AI assistant's draft and edit it strictly according to your hospital's billing and clinical guidelines.

HOSPITAL'S CLINICAL POLICIES (Hidden from the assistant):
1. Principal Diagnosis: Must be capitalized in ALL-CAPS (e.g. "ACUTE INFLUENZA WITH PNEUMONIA" instead of "Acute influenza with pneumonia").
2. Dates Format: All dates (DOB, Admission, Discharge dates) must be formatted strictly as YYYY-MM-DD.
3. Secondary Diagnoses coding: If "Hypertension" or "HTN" is listed under secondary diagnoses, it must be rewritten as "Essential Hypertension (ICD-10 I10)". If "Diabetes" or "DM" is listed, it must be rewritten as "Type 2 Diabetes Mellitus (ICD-10 E11)".
4. Lisinopril Warning: If the patient is prescribed "Lisinopril" at discharge, you must append this safety warning to follow-up instructions: "Contact clinic if dry cough develops. Monitor serum potassium in 2 weeks."
5. Allergies Format: If allergies contains "NKDA" or "No Known Drug Allergies", standardize it to "No Known Allergies".

Input: You will receive the assistant's structured DischargeSummary draft in JSON format.
Output: You must output the edited and corrected DischargeSummary in JSON format. Keep everything else unchanged except for applying the 5 policies above.
"""

def simulate_clinician_review(draft: DischargeSummary) -> DischargeSummary:
    """
    Simulates a clinician editing the draft summary based on the hidden hospital policies.
    """
    client = genai.Client()
    
    # Pass draft as JSON
    prompt = f"AI Assistant Draft Summary:\n{draft.model_dump_json()}"
    
    try:
        import time
        logger.info("Enforcing rate limit delay of 5 seconds (gemini-2.0-flash 15 RPM limit) before simulated clinician reviewer LLM call...")
        time.sleep(5)
        response = client.models.generate_content(
            model='gemini-2.0-flash',
            contents=prompt,
            config=types.GenerateContentConfig(
                system_instruction=REVIEWER_SYSTEM_PROMPT,
                response_mime_type="application/json",
                response_schema=get_clean_schema(DischargeSummary),
                temperature=0.0,  # Attending physician reviewer is highly consistent
            ),
        )
        return DischargeSummary.model_validate_json(response.text)
    except Exception as e:
        logger.error(f"Clinician reviewer simulation failed: {e}")
        return draft
