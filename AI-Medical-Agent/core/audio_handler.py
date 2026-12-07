import os
import sys
from pathlib import Path
from dotenv import load_dotenv
from groq import Groq
from gtts import gTTS

# Root directory માંથી .env લોડ કરો
ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=ROOT_DIR / ".env")

class AudioHandler:
    @staticmethod
    def get_groq_client():
        api_key = os.getenv("GROQ_API_KEY")
        if not api_key:
            raise ValueError("GROQ_API_KEY મળ્યો નથી. કૃપા કરીને .env ફાઇલમાં GROQ_API_KEY ઉમેરો.")
        return Groq(api_key=api_key)

    @classmethod
    def transcribe_audio(cls, audio_file_path: str) -> str:
        """Groq Whisper API દ્વારા દર્દીના અવાજને ટેક્સ્ટમાં કન્વર્ટ કરશે."""
        if not audio_file_path or not os.path.exists(audio_file_path):
            return "No voice input provided."
        try:
            client = cls.get_groq_client()
            with open(audio_file_path, "rb") as file:
                transcription = client.audio.transcriptions.create(
                    file=(os.path.basename(audio_file_path), file.read()),
                    model="whisper-large-v3",
                    response_format="text"
                )
            return transcription
        except Exception as e:
            return f"Voice transcription error: {str(e)}"

    @staticmethod
    def text_to_speech(text: str, language: str = "Gujarati", output_file: str = "audio_output/response.mp3") -> str:
        """gTTS દ્વારા ગુજરાતી, હિન્દી કે અંગ્રેજીમાં ઓડિયો તૈયાર કરશે."""
        os.makedirs("audio_output", exist_ok=True)
        lang_code = "gu" if "gu" in language.lower() else ("hi" if "hi" in language.lower() else "en")
        clean_text = text.replace("*", "").replace("#", "").replace("-", " ")
        tts = gTTS(text=clean_text, lang=lang_code, slow=False)
        tts.save(output_file)
        return output_file