# Clinical Agentic AI for Structured Discharge Summaries

This repository contains an agentic AI system built in Python to ingest messy patient clinical notes in PDF format and generate structured, clinically safe Discharge Summary Drafts for clinician review.

## System Architecture & Agent Design

The system implements a structured **Planner-Tool Agent Loop** built from scratch to maximize control, clinical safety, and observability.

```mermaid
graph TD
    Start([Start]) --> ListFiles[Tool: list_patient_files]
    ListFiles --> LoopStart{State complete or step cap?}
    
    LoopStart -- No --> Planner[LLM Planner: Analyze State & History]
    Planner --> Decision{Select Action}
    
    Decision -- read_patient_note --> ReadNote[Tool: read_patient_note]
    ReadNote --> ExtractInfo[LLM Clinical Extractor]
    ExtractInfo --> MergeState[Merge Variables & Detect Conflicts]
    MergeState --> UpdateHistory[Log Action Trace]
    UpdateHistory --> LoopStart
    
    Decision -- lookup_drug_interactions --> CheckDrugs[Tool: lookup_drug_interactions]
    CheckDrugs --> UpdateHistory
    
    Decision -- reconcile_medications --> RecMeds[Tool: reconcile_medications]
    RecMeds --> LLMRec[LLM Pharmacist: Find Reasons in Text]
    LLMRec --> UpdateHistory
    
    Decision -- flag_conflict_or_safety --> FlagIssue[Tool: flag_conflict_or_safety]
    FlagIssue --> UpdateHistory
    
    Decision -- compile_discharge_summary --> CompileSummary[LLM Structured Generator]
    LoopStart -- Yes (or Cap) --> CompileSummary
    
    CompileSummary --> SaveOutputs[Save JSON/MD Drafts and Traces]
    SaveOutputs --> End([End])
```

### Module Roles:
1. **`schemas.py`**: Declares Pydantic schemas (using Pydantic v2) for patient demographics, medication reconciliation structures, and the final summary. This guarantees deterministic structure.
2. **`extractor.py`**: Safe PDF text extraction using PyMuPDF (`fitz`).
3. **`state.py`**: Models the agent state, documenting trace history, gathered variables, conflicts, safety escalations, missing fields, and active plans.
4. **`planner.py`**: The planner LLM (Gemini 2.5 Flash). Operates deterministically (`temperature=0.0`) using Structured Outputs (`response_schema=PlannerDecision`) to evaluate history, manage the plan, and select tools.
5. **`tools.py`**: Exposes execution tools to the agent, including file listing, note reading, mock drug-interaction database lookups, and medication reconciliation comparison.
6. **`agent.py`**: Coordinates step transitions, increments iteration counts (subject to a hard limit), executes tools, extracts clinical variables dynamically from note contents, and updates state.
7. **`generator.py`**: Synthesizes the collected evidence and notes into a verified `DischargeSummary` draft using Gemini structured outputs.
8. **`logger.py`**: Formats and writes the execution trace to `trace_<id>_<timestamp>.json` and a human-readable `trace_<id>_<timestamp>.md` file.
9. **`config.py`**: Verifies the environment and sets up console logging.
10. **`main.py`**: CLI entrypoint to process a patient folder or run the Part 2 evaluation.

---

## Clinical Safety Guardrails

### 1. No Fabrication (Refusal to Hallucinate)
The core guardrail is a absolute refusal to invent details:
- **Default Missing Values**: The Pydantic model initializes all string fields to `"MISSING"`.
- **Extraction Phase**: The `extract_clinical_data_from_note` LLM only extracts values explicitly supported by note text; unsupported fields are left empty.
- **Synthesis Phase**: The structured summary generator validates fields. If name, DOB, MRN, admission dates, or diagnoses remain empty, the system appends them to `missing_fields` and outputs `"MISSING"` to ensure they stand out for clinician audit.
- **Final Warning**: Every generated Markdown summary starts with a bold critical warning indicating it is a clinician-review draft.

### 2. Medication Reconciliation
Rather than simply list medications, the agent compares admission and discharge medication sets using a two-tier process:
1. **Deterministic Matching**: `tools.reconcile_medications` identifies stopped, added, or dosage-changed medications based on base drug name.
2. **Clinical Reason Search**: The agent executes an LLM-pharmacist step (`reconcile_medications_with_notes`) which scans all note text to find reasons for each change. If no reason is documented, the reason is set to `"Missing - No documented reason found"` and `needs_reconciliation` is set to `True`, which flags the medication for clinician review.

### 3. Conflict Detection
To handle contradicting source notes (e.g. conflicting dates or diagnoses):
- When variables are extracted page-by-page, the state merging logic (`merge_extracted_data`) compares new values against previously stored ones.
- If a value has already been set by a previous document and the new document states a different value, a conflict is raised: `"Conflict in [field]: 'valueA' (found in noteA.pdf) vs 'valueB' (found in noteB.pdf)"`.
- The conflict is logged in `state.conflicts` and preserved in the final output, alerting the clinician.

### 4. Robust Failure Handling
- **Missing File Reads**: If a file path is invalid or PyMuPDF fails, the extractor returns a warning string (`ERROR_READING_FILE`) instead of crashing. The agent registers this result in history, prompting the planner to proceed with alternative files or compile with current findings.
- **API Failures**: If Gemini fails to respond or timeouts, the planner catches the error and generates a fallback `PlannerDecision` to compile the discharge summary immediately, ensuring the loop terminates cleanly.

---

## Part 2: Learning from Clinician Edits (Self-Improvement Loop)

Clinicians edit drafts in production. We simulate this feedback loop to learn clinician preferences and reduce editing burden over time:

1. **Simulated Reviewer (`learning/reviewer.py`)**: A separate LLM simulating an attending physician applying a consistent hospital policy:
   - Capitalize principal diagnoses (ALL-CAPS).
   - Format all dates as `YYYY-MM-DD`.
   - Coding secondary diagnoses: Standardize "Hypertension" to "Essential Hypertension (ICD-10 I10)" and "Diabetes" to "Type 2 Diabetes Mellitus (ICD-10 E11)".
   - Append safety warnings to follow-up instructions if Lisinopril is prescribed.
   - Standardize allergies to "No Known Allergies".
2. **Accuracy/Burden Metric**: Measures normalized character-level Levenshtein distance:
   $$\text{Clinician Burden} = \frac{\text{Levenshtein}(JSON(\text{Draft}), JSON(\text{Reviewed}))}{\max(\text{Length}(\text{Draft}), \text{Length}(\text{Reviewed}))}$$
   $$\text{Burden Reward} = 1.0 - \text{Clinician Burden}$$
3. **Learning Mechanism (Structured Correction Memory)**:
   - After review, the system uses an LLM to compare the draft against the reviewed summary, extracting general guidelines (e.g. *"Ensure dates are in YYYY-MM-DD format"*).
   - These rules are appended to a persistent disk-based preferences file (`learning_memory.json`).
   - During subsequent runs, these guidelines are injected into the agent's prompts under `state.learning_context`.
   - **Safety Guarantee**: Injected guidelines do not change the core safety validation schema or code, meaning the system never bypasses conflict or drug interaction checks.

---

## Installation & Execution

### Prerequisites
- Python 3.11 or later
- Gemini API Key

### Setup
1. Clone the repository and navigate into it.
2. Install dependencies:
   ```bash
   py -m pip install -r requirements.txt
   ```
3. Create a `.env` file in the root directory:
   ```env
   GEMINI_API_KEY=your_gemini_api_key_here
   ```

### Running the Agent on a Patient Directory
We have pre-generated synthetic PDF folders in `data/patient_001` and `data/patient_002` for testing.

To run the agent on Patient 1:
```bash
py main.py --patient-dir data/patient_001 --output-dir output
```

This will write:
- `output/draft_patient_001.json` (Structured JSON draft)
- `output/draft_patient_001.md` (Readable clinical draft)
- `output/trace_patient_001_*.json` (State trace data)
- `output/trace_patient_001_*.md` (Step-by-step reasoning log)

### Running the Part 2 Learning Loop Evaluation
To run the evaluation loop across 3 iterations and view the learning curve:
```bash
py main.py --learning-loop
```

This will output:
- Log messages showing the agent adapting to clinician edits.
- A summary table displaying **Average Edit Distance** and the percentage of **Clinician Burden Reduction** over iterations.
- A summary of preferences learned dynamically on disk (`learning_memory.json`).
- Curve details in `learning_curve.json`.

---

## Limitations & Future Extensions

1. **Character-Level Edit Distance Sensitivity**: Character Levenshtein distance is sensitive to whitespace and JSON field ordering. A segment-based or semantic edit distance (checking which medical terms were modified) would offer a cleaner learning signal.
2. **Context Window Limitations**: For very large patient records, injecting full note texts into the final generator prompt can approach context limits. Future versions should use semantic vector search (RAG) to fetch only note passages matching specific missing summary fields.
3. **Multi-turn Doctor Collaboration**: The learning memory is batch-updated. An interactive chat interface would let the clinician clarify *why* an edit was made, refining preference extraction.
