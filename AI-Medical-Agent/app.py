import sys
import os
import asyncio
from pathlib import Path

# Fix for Windows asyncio ConnectionResetError (WinError 10054) on Python 3.13
if sys.platform == "win32":
    asyncio.set_event_loop_policy(asyncio.WindowsSelectorEventLoopPolicy())

ROOT_DIR = Path(__file__).resolve().parent
if str(ROOT_DIR) not in sys.path:
    sys.path.insert(0, str(ROOT_DIR))

import gradio as gr
from core.graph import build_medical_agent_graph

# Initialize LangGraph Agent
agent = build_medical_agent_graph()

def process_case(image_file, audio_file, language):
    if not image_file and not audio_file:
        return "⚠️ કૃપા કરીને રિપોર્ટની ઇમેજ અથવા તમારો ઓડિયો પ્રશ્ન આપો.", None
    
    try:
        initial_state = {
            "image_path": str(image_file) if image_file else None,
            "audio_path": str(audio_file) if audio_file else None,
            "patient_language": language,
            "patient_voice_query": "",
            "raw_extracted_medical_data": "",
            "patient_explanation_text": "",
            "audio_response_path": ""
        }
        
        output = agent.invoke(initial_state)
        text_res = output.get("patient_explanation_text", "No response generated.")
        audio_res = output.get("audio_response_path", None)
        
        if audio_res and not os.path.exists(audio_res):
            audio_res = None
            
        return text_res, audio_res
    except Exception as e:
        return f"🚨 સિસ્ટમ એરર: {str(e)}", None

with gr.Blocks(title="AI Medical Explainer") as demo:
    gr.Markdown("""
    # 🩺 AI Smart Medical Report & Prescription Explanatory Agent
    ### 🎙️ Multi-Modal: Vision (Groq/Gemini) + Voice (Whisper) + Reasoning (LangGraph) + Audio (gTTS)
    """)
    
    with gr.Row():
        with gr.Column(scale=1):
            image_in = gr.Image(type="filepath", label="📄 Upload Medical Report / Prescription (Image)")
            audio_in = gr.Audio(sources=["microphone", "upload"], type="filepath", label="🎤 Patient Voice Query (Optional)")
            lang_in = gr.Dropdown(
                choices=["Gujarati", "Hindi", "English"],
                value="Gujarati",
                label="🌐 Select Explanation Language"
            )
            submit_btn = gr.Button("🔍 Analyze Report & Explain", variant="primary")
            
        with gr.Column(scale=1):
            text_out = gr.Markdown(label="📋 Detailed Explanation & Schedule")
            audio_out = gr.Audio(label="🔊 Listen to Voice Explanation", type="filepath")
            
    submit_btn.click(
        fn=process_case,
        inputs=[image_in, audio_in, lang_in],
        outputs=[text_out, audio_out]
    )

if __name__ == "__main__":
    demo.launch(theme=gr.themes.Soft(primary_hue="teal", neutral_hue="slate"))