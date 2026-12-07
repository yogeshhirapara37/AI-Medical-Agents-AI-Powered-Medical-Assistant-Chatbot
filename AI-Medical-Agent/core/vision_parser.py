import os
import sys
import ssl
from pathlib import Path
from dotenv import load_dotenv
from PIL import Image

# Fix for SSL Certificate Verification error on Windows Python
ssl._create_default_https_context = ssl._create_unverified_context

import easyocr

ROOT_DIR = Path(__file__).resolve().parent.parent
load_dotenv(dotenv_path=ROOT_DIR / ".env")

# Global reader instance
_reader = None

def get_reader():
    global _reader
    if _reader is None:
        print("\n[DEBUG ⏳] Downloading/Loading EasyOCR model for first time...")
        _reader = easyocr.Reader(['en'], gpu=False)
    return _reader

class VisionParser:
    @classmethod
    def analyze_medical_document(cls, image_path: str) -> str:
        if not image_path or not os.path.exists(str(image_path)):
            return "No document image uploaded."
        
        print(f"\n[DEBUG 📸] Reading image locally with EasyOCR: {image_path}")
        
        try:
            reader = get_reader()
            
            # Convert image (.jfif, .png, .webp) to standard RGB JPEG
            temp_jpg_path = os.path.join(ROOT_DIR, "temp_ocr_image.jpg")
            with Image.open(image_path) as img:
                rgb_img = img.convert("RGB")
                rgb_img.save(temp_jpg_path, format="JPEG", quality=95)
            
            # Read text
            results = reader.readtext(temp_jpg_path, detail=0)
            
            # Cleanup temp file
            if os.path.exists(temp_jpg_path):
                os.remove(temp_jpg_path)
                
            if not results:
                return "Error: No readable text found in the document image."
                
            extracted_text = "\n".join(results)
            print(f"[DEBUG ✅] Local OCR Extraction Success!")
            print(f"[DEBUG 📝] Extracted Raw Text:\n{extracted_text[:300]}...\n")
            return extracted_text
            
        except Exception as e:
            print(f"[DEBUG ❌] EasyOCR Extraction Error: {e}")
            return f"Error extracting text from image: {str(e)}"