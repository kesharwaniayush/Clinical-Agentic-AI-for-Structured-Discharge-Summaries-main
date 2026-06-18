import os
import json
import logging
from pydantic import BaseModel, Field
from google import genai
from google.genai import types
from schemas import DischargeSummary, get_clean_schema

logger = logging.getLogger("discharge_agent.memory")

def levenshtein_distance(s1: str, s2: str) -> int:
    """
    Computes character-level Levenshtein distance.
    """
    if len(s1) < len(s2):
        return levenshtein_distance(s2, s1)
    if len(s2) == 0:
        return len(s1)

    previous_row = list(range(len(s2) + 1))
    for i, c1 in enumerate(s1):
        current_row = [i + 1]
        for j, c2 in enumerate(s2):
            insertions = previous_row[j + 1] + 1
            deletions = current_row[j] + 1
            substitutions = previous_row[j] + (c1 != c2)
            current_row.append(min(insertions, deletions, substitutions))
        previous_row = current_row

    return previous_row[-1]

def normalized_edit_distance(s1: str, s2: str) -> float:
    """
    Normalizes Levenshtein distance to range [0.0, 1.0].
    """
    dist = levenshtein_distance(s1, s2)
    max_len = max(len(s1), len(s2))
    if max_len == 0:
        return 0.0
    return dist / max_len

class PreferenceList(BaseModel):
    rules: list[str] = Field(
        ..., 
        description="List of clinical transcription guidelines or preferences extracted from the doctor's changes."
    )

class ClinicianMemoryStore:
    def __init__(self, memory_file: str = "learning_memory.json"):
        self.memory_file = memory_file
        self.preferences = []
        self.load()
        
    def load(self):
        if os.path.exists(self.memory_file):
            try:
                with open(self.memory_file, "r", encoding="utf-8") as f:
                    data = json.load(f)
                    self.preferences = data.get("preferences", [])
                    logger.info(f"Loaded {len(self.preferences)} clinician preferences from memory.")
            except Exception as e:
                logger.error(f"Failed to load memory file: {e}")
                self.preferences = []
                
    def save(self):
        try:
            with open(self.memory_file, "w", encoding="utf-8") as f:
                json.dump({"preferences": self.preferences}, f, indent=2, ensure_ascii=False)
            logger.info("Saved clinician preferences to memory.")
        except Exception as e:
            logger.error(f"Failed to save memory file: {e}")
            
    def clear(self):
        self.preferences = []
        if os.path.exists(self.memory_file):
            try:
                os.remove(self.memory_file)
                logger.info("Cleared clinician memory store on disk.")
            except Exception as e:
                logger.error(f"Failed to delete memory file: {e}")
            
    def get_preference_prompt(self) -> str:
        if not self.preferences:
            return ""
        prompt = "=== ATTENDING CLINICIAN PREFERENCES AND POLICIES ===\n"
        prompt += "Based on previous clinician reviews, you MUST apply the following formatting and billing rules:\n"
        for pref in self.preferences:
            prompt += f"- {pref}\n"
        prompt += "====================================================\n"
        return prompt
        
    def add_preference(self, rule: str):
        # Prevent exact duplicates or minor spacing differences
        rule_clean = rule.strip()
        if not rule_clean:
            return
        
        rule_lower = rule_clean.lower()
        if not any(p.lower() == rule_lower for p in self.preferences):
            self.preferences.append(rule_clean)
            self.save()
            
    def extract_and_store_preferences(self, original: DischargeSummary, edited: DischargeSummary):
        """
        Calls Gemini to compare original vs edited JSON drafts and extract transcription rules.
        """
        # Calculate edit distance first. If zero, no preferences to extract.
        original_json = original.model_dump_json()
        edited_json = edited.model_dump_json()
        if original_json == edited_json:
            return
            
        client = genai.Client()
        prompt = f"""Compare the original AI assistant draft and the clinician edited version.
Explain the differences and formulate them as general preference guidelines or billing rules for future drafts.
Keep the rules concise. E.g., 'Ensure the principal diagnosis is written in ALL-CAPS.' or 'Format dates as YYYY-MM-DD.'
Focus on what the clinician corrected.

Original AI Draft:
{original_json}

Clinician Corrected Draft:
{edited_json}
"""
        try:
            import time
            logger.info("Enforcing rate limit delay of 5 seconds (gemini-2.0-flash 15 RPM limit) before preference extraction LLM call...")
            time.sleep(5)
            response = client.models.generate_content(
                model='gemini-2.0-flash',
                contents=prompt,
                config=types.GenerateContentConfig(
                    response_mime_type="application/json",
                    response_schema=get_clean_schema(PreferenceList),
                    temperature=0.0,
                ),
            )
            res = PreferenceList.model_validate_json(response.text)
            for rule in res.rules:
                self.add_preference(rule)
        except Exception as e:
            logger.error(f"Failed to extract clinician preferences via LLM: {e}")
