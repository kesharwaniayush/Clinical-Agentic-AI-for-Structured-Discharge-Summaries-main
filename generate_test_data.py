import os
import fitz  # PyMuPDF

def create_pdf_from_text(filename: str, text: str):
    """
    Creates a simple PDF file containing the specified text lines using PyMuPDF.
    """
    os.makedirs(os.path.dirname(filename), exist_ok=True)
    doc = fitz.open()
    page = doc.new_page()
    lines = text.strip().split("\n")
    
    y = 50
    for line in lines:
        # Wrap pages if text runs long, but for test data single page is sufficient.
        if y > 750:
            page = doc.new_page()
            y = 50
        page.insert_text(fitz.Point(50, y), line, fontsize=10, fontname="helv")
        y += 15
        
    doc.save(filename)
    doc.close()

def generate_all_synthetic_data():
    """
    Generates two synthetic patient directories containing PDF clinical notes.
    """
    print("Generating synthetic patient notes...")
    
    # ------------------ PATIENT 1 (John Doe) ------------------
    patient_001_dir = "data/patient_001"
    
    admission_note_001 = """
HOSPITAL ADMISSION NOTE
-----------------------
Patient Name: John Doe
Date of Birth: October 10, 1980
Medical Record Number: MRN-88291
Admission Date: October 12, 2023
Discharge Date: October 15, 2023

Chief Complaint: Acute chest pain radiating to the left arm for 3 hours.
History of Present Illness: 43-year-old male with history of coronary artery disease risk factors. Complaining of substernal pressure, rated 8/10.

Past Medical History:
- Hypertension
- Dyslipidemia

Home/Admission Medications:
1. Lisinopril 10mg daily
2. Atorvastatin 40mg daily

Allergies: NKDA (No Known Drug Allergies)

Initial Plan: Admit to Coronary Care Unit (CCU). Monitor telemetry, obtain serial ECGs and cardiac enzymes.
"""
    
    progress_note_001 = """
CARDIOLOGY PROGRESS NOTE
------------------------
Patient Name: John Doe
MRN: MRN-88291
Date: October 14, 2023

Course Update: Patient's chest pain has resolved. Serial troponins peaked at 4.2 and have since normalized. Telemetry showed no arrhythmias. ECG showed mild T-wave inversion in lateral leads.
Diagnosis: Confirmed Acute Coronary Syndrome (ACS) - Non-ST Elevation Myocardial Infarction (NSTEMI).

Procedures: Diagnostic Coronary Angiogram performed on Oct 13, 2023. Showed 70% stenosis in the mid-LAD, treated with a drug-eluting stent. Successful procedure, no complications.

Plan & Medication Changes:
- Suspect dry cough during hospitalization is secondary to Lisinopril. Discontinued Lisinopril 10mg.
- Started Ramipril 5mg daily as a replacement ACE-inhibitor.
- Added Metoprolol Succinate 25mg daily for post-MI cardioprotection.
- Added Aspirin 81mg daily.
- Atorvastatin 40mg daily continued.

Discharge Planning: Patient is stable for discharge. Scheduled for discharge on October 16, 2023.
"""

    create_pdf_from_text(os.path.join(patient_001_dir, "admission_note.pdf"), admission_note_001)
    create_pdf_from_text(os.path.join(patient_001_dir, "cardiology_progress_note.pdf"), progress_note_001)
    print("Created Patient 1 (John Doe) source note PDFs.")
    
    # ------------------ PATIENT 2 (Jane Smith) ------------------
    patient_002_dir = "data/patient_002"
    
    admission_note_002 = """
HOSPITAL ADMISSION NOTE
-----------------------
Patient Name: Jane Smith
Date of Birth: May 4, 1975
Medical Record Number: MRN-99401
Admission Date: November 05, 2023
Discharge Date: November 08, 2023

Chief Complaint: Fever, productive cough with rusty sputum, and progressive dyspnea.
Diagnosis: Right Lower Lobe Lobar Pneumonia.

Past Medical History:
- Hypertension (HTN)
- Asthma

Admission Medications:
1. Lisinopril 20mg daily
2. Spironolactone 25mg daily

Allergies: Penicillin (reaction: rash)

Initial Plan: Inpatient admission for IV antibiotics. Obtain sputum and blood cultures.
"""
    
    lab_results_002 = """
CLINICAL LABORATORY REPORT
--------------------------
Patient Name: Jane Smith
MRN: MRN-99401
Report Date: November 06, 2023

Microbiology:
- Blood Culture x2: RESULTS PENDING (collected 11/05)
- Sputum Culture: RESULTS PENDING (collected 11/05)

Hematology:
- WBC count: 14.5 K/uL (High, reference 4.0 - 11.0)
- Hemoglobin: 12.1 g/dL (Normal)
"""
    
    discharge_meds_002 = """
DISCHARGE MEDICATION RECORD
---------------------------
Patient Name: Jane Smith
MRN: MRN-99401
Date: November 08, 2023

The following medications are prescribed for use after discharge:
1. Lisinopril 20mg daily (continued)
2. Spironolactone 25mg daily (continued)
3. Amoxicillin-Clavulanate (Augmentin) 875-125mg BID for 7 days (Added for pneumonia treatment)
4. Albuterol HFA Inhaler 90mcg, 2 puffs every 4 hours as needed for shortness of breath (Added for asthma control)

Follow-up Instructions: Follow up with PCP in 1 week. Shortness of breath warning signs reviewed.
"""

    create_pdf_from_text(os.path.join(patient_002_dir, "admission_note.pdf"), admission_note_002)
    create_pdf_from_text(os.path.join(patient_002_dir, "laboratory_results.pdf"), lab_results_002)
    create_pdf_from_text(os.path.join(patient_002_dir, "discharge_medications.pdf"), discharge_meds_002)
    print("Created Patient 2 (Jane Smith) source note PDFs.")
    print("All synthetic patient notes generated successfully!")

if __name__ == "__main__":
    generate_all_synthetic_data()
