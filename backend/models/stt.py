import os
import requests
import io
from typing import Optional, Tuple

STT_MODEL_NAME = "groq-whisper-large-v3"

def transcribe(audio_bytes: bytes, lang_hint: Optional[str] = None) -> Tuple[str, str, float]:
    api_key = os.environ.get("GROQ_API_KEY", "").strip()
    if not api_key:
        print("[STT] No GROQ_API_KEY provided.")
        return "", lang_hint or "en", 0.0

    url = "https://api.groq.com/openai/v1/audio/transcriptions"
    headers = {"Authorization": f"Bearer {api_key}"}
    files = {
        "file": ("audio.webm", audio_bytes, "audio/webm")
    }
    data = {
        "model": "whisper-large-v3"
    }
    if lang_hint and lang_hint in ["en", "mr"]:
        data["language"] = lang_hint
    
    try:
        res = requests.post(url, headers=headers, files=files, data=data, timeout=15)
        if res.status_code == 200:
            result = res.json()
            text = result.get("text", "").strip()
            return text, lang_hint or "en", 0.95
        else:
            print(f"[STT] Groq API error: {res.text}")
    except Exception as e:
        print(f"[STT] Exception during transcription: {e}")
        
    return "", lang_hint or "en", 0.0

def stt_status() -> dict:
    return {"name": STT_MODEL_NAME, "status": "active"}
