"""
Clinical record summarization using Groq LLM
Converts medical notes to structured JSON format
"""
import json
import re
from typing import Dict, List
from app.llm.groq_client import GroqClient


class ClinicalSummarizer:
    """Summarizes clinical notes into structured JSON format"""
    
    def __init__(self, groq_client: GroqClient = None):
        """
        Initialize the summarizer
        
        Args:
            groq_client: GroqClient instance (creates new one if not provided)
        """
        self.groq_client = groq_client or GroqClient()
        
        self.system_prompt = """You are a medical AI assistant specializing in extracting structured information from clinical notes.

Your task is to analyze medical notes and extract key information into a structured JSON format.

Always respond with valid JSON in the following format:
{
    "patient": "Patient name or identifier",
    "diagnosis": "Primary diagnosis or diagnoses",
    "treatment": "Treatment plan or medications prescribed",
    "follow_up": "Follow-up instructions or next steps",
    "date": "Date of visit if mentioned",
    "additional_notes": "Any other relevant information"
}

If information is not available in the note, use "Not specified" as the value.
Ensure your response is valid JSON only, without any additional text or markdown formatting."""
    
    def summarize(self, note_text: str) -> Dict:
        """
        Summarize a single clinical note
        
        Args:
            note_text: Raw clinical note text
            
        Returns:
            Structured dictionary with clinical information
        """
        prompt = f"""Analyze the following clinical note and extract structured information:

{note_text}

Respond with JSON only."""
        
        try:
            response = self.groq_client.generate(
                prompt=prompt,
                system_prompt=self.system_prompt,
                temperature=0.1  # Low temperature for consistent structured output
            )
            
            # Extract JSON from response
            json_match = re.search(r'\{.*\}', response, re.DOTALL)
            if json_match:
                json_str = json_match.group(0)
                summary = json.loads(json_str)
            else:
                # Fallback parsing
                summary = json.loads(response)
            
            # Ensure all required fields are present
            required_fields = ["patient", "diagnosis", "treatment", "follow_up"]
            for field in required_fields:
                if field not in summary:
                    summary[field] = "Not specified"
            
            # Add metadata
            summary['original_text'] = note_text
            summary['summarized'] = True
            
            return summary
            
        except json.JSONDecodeError as e:
            # If JSON parsing fails, create a basic structure
            return {
                "patient": "Not specified",
                "diagnosis": "Not specified",
                "treatment": "Not specified",
                "follow_up": "Not specified",
                "original_text": note_text,
                "summarized": False,
                "error": f"JSON parsing error: {str(e)}",
                "raw_response": response
            }
        except Exception as e:
            return {
                "patient": "Not specified",
                "diagnosis": "Not specified",
                "treatment": "Not specified",
                "follow_up": "Not specified",
                "original_text": note_text,
                "summarized": False,
                "error": str(e)
            }
    
    def batch_summarize(self, note_texts: List[str]) -> List[Dict]:
        """
        Summarize multiple clinical notes
        
        Args:
            note_texts: List of raw clinical note texts
            
        Returns:
            List of structured dictionaries
        """
        summaries = []
        for note_text in note_texts:
            summary = self.summarize(note_text)
            summaries.append(summary)
        
        return summaries
    
    def validate_summary(self, summary: Dict) -> bool:
        """
        Validate that a summary has all required fields
        
        Args:
            summary: Summary dictionary
            
        Returns:
            True if valid, False otherwise
        """
        required_fields = ["patient", "diagnosis", "treatment", "follow_up"]
        return all(field in summary for field in required_fields)
    
    def extract_diagnosis_list(self, summaries: List[Dict]) -> List[str]:
        """
        Extract unique diagnoses from summaries
        
        Args:
            summaries: List of summary dictionaries
            
        Returns:
            List of unique diagnoses
        """
        diagnoses = set()
        for summary in summaries:
            if summary.get("diagnosis") and summary["diagnosis"] != "Not specified":
                diagnoses.add(summary["diagnosis"])
        
        return list(diagnoses)
    
    def extract_treatment_list(self, summaries: List[Dict]) -> List[str]:
        """
        Extract unique treatments from summaries
        
        Args:
            summaries: List of summary dictionaries
            
        Returns:
            List of unique treatments
        """
        treatments = set()
        for summary in summaries:
            if summary.get("treatment") and summary["treatment"] != "Not specified":
                treatments.add(summary["treatment"])
        
        return list(treatments)
    
    def find_patients_with_diagnosis(self, summaries: List[Dict], diagnosis: str) -> List[str]:
        """
        Find patients with a specific diagnosis
        
        Args:
            summaries: List of summary dictionaries
            diagnosis: Diagnosis to search for
            
        Returns:
            List of patient names
        """
        patients = []
        diagnosis_lower = diagnosis.lower()
        
        for summary in summaries:
            if summary.get("diagnosis"):
                if diagnosis_lower in summary["diagnosis"].lower():
                    patient = summary.get("patient", "Unknown")
                    if patient != "Not specified":
                        patients.append(patient)
        
        return patients
