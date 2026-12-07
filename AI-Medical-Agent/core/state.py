from typing import TypedDict, Optional

class MedicalAgentState(TypedDict):
    image_path: Optional[str]
    audio_path: Optional[str]
    patient_language: str
    patient_voice_query: str
    raw_extracted_medical_data: str
    patient_explanation_text: str
    audio_response_path: str