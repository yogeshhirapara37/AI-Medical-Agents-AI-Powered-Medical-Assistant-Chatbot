import os
import sys
from pathlib import Path
from dotenv import load_dotenv

ROOT_DIR = Path(__file__).resolve().parent.parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

load_dotenv(dotenv_path=ROOT_DIR / ".env")

from langchain_groq import ChatGroq
from langchain_core.prompts import ChatPromptTemplate
from langgraph.graph import StateGraph, END

from core.state import MedicalAgentState
from core.audio_handler import AudioHandler
from core.vision_parser import VisionParser

def get_llm():
    groq_key = os.getenv("GROQ_API_KEY")
    return ChatGroq(
        model="llama-3.3-70b-versatile",
        temperature=0.0,
        groq_api_key=groq_key
    )

def ingestion_node(state: MedicalAgentState) -> dict:
    raw_text = ""
    voice_query = ""
    if state.get("image_path"):
        raw_text = VisionParser.analyze_medical_document(state["image_path"])
    if state.get("audio_path"):
        voice_query = AudioHandler.transcribe_audio(state["audio_path"])
    return {
        "raw_extracted_medical_data": raw_text,
        "patient_voice_query": voice_query
    }

def medical_reasoning_node(state: MedicalAgentState) -> dict:
    doc_data = state.get("raw_extracted_medical_data", "")
    voice_query = state.get("patient_voice_query", "None")
    language = state.get("patient_language", "Gujarati")
    
    # જો ઇમેજમાંથી ડેટા ન મળ્યો હોય તો સ્પષ્ટ એરર દર્શાવો
    if not doc_data or "Error" in doc_data:
        return {"patient_explanation_text": f"⚠️ રિપોર્ટ વાંચવામાં તકલીફ થઈ: {doc_data}\nકૃપા કરીને ફરી સ્પષ્ટ ફોટો અપલોડ કરો."}

    try:
        llm = get_llm()
        prompt = ChatPromptTemplate.from_template(
            """તમે એક અનુભવી ક્લિનિકલ એક્સપર્ટ છો.
દર્દીના નીચે આપેલા સાચા મેડિકલ પ્રિસ્ક્રિપ્શન/રિપોર્ટનું વિશ્લેષણ કરો:

--- પ્રિસ્ક્રિપ્શન ડેટા ---
{doc_data}
----------------------------

દર્દીનો ઓડિયો પ્રશ્ન: {voice_query}

આ ડેટાના આધારે દર્દી માટે {language} માં સંપૂર્ણ વિગતવાર જવાબ આપો:

1. 👤 **દર્દીની માહિતી અને નિદાન (Patient & Diagnosis):**
   - દર્દીનું નામ, ઉંમર, વજન અને ડૉક્ટરે શું નિદાન (Diagnosis) કર્યું છે.

2. 🔬 **જરૂરી લેબ ટેસ્ટ્સ (Recommended Investigations):**
   - પ્રિસ્ક્રિપ્શનમાં લખેલા તમામ ટેસ્ટ્સ (દા.ત. Lipid Profile, Sugar, LFT, TSH).

3. 💊 **દવાઓનું ટાઇમટેબલ (Medication Timetable):**
   - દરેક દવાનું નામ, ડોઝ (Strength), ક્યારે લેવી (દિવસમાં કેટલી વાર) અને કેટલા સમય સુધી.

4. 🥗 **દર્દી માટે જીવનશૈલીની સલાહ (Lifestyle Advice):**
   - ડૉક્ટરે આપેલી કસરત અને ખોરાકની સલાહ.

5. ⚠️ **મેડિકલ ડિસ્ક્લેમર:**
   - આ માત્ર માહિતી માટે છે, ડૉક્ટરની સલાહ મુજબ જ દવા લેવી."""
        )
        
        chain = prompt | llm
        res = chain.invoke({
            "language": language,
            "doc_data": doc_data,
            "voice_query": voice_query
        })
        return {"patient_explanation_text": res.content}
    except Exception as e:
        return {"patient_explanation_text": f"LLM Reasoning Error: {str(e)}"}

def audio_synthesis_node(state: MedicalAgentState) -> dict:
    lang = state.get("patient_language", "Gujarati")
    text_to_speak = state.get("patient_explanation_text", "")
    try:
        audio_path = AudioHandler.text_to_speech(
            text=text_to_speak,
            language=lang,
            output_file="audio_output/medical_explanation.mp3"
        )
    except Exception:
        audio_path = None
    return {"audio_response_path": audio_path}

def build_medical_agent_graph():
    workflow = StateGraph(MedicalAgentState)
    workflow.add_node("ingest", ingestion_node)
    workflow.add_node("reasoning", medical_reasoning_node)
    workflow.add_node("synthesis", audio_synthesis_node)

    workflow.set_entry_point("ingest")
    workflow.add_edge("ingest", "reasoning")
    workflow.add_edge("reasoning", "synthesis")
    workflow.add_edge("synthesis", END)

    return workflow.compile()