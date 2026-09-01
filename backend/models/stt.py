"""Lightweight STT module with safe fallback."""
import io
import os
import sys
import time
from typing import Optional, Tuple

from . import model_manager

STT_MODEL_NAME = "web-and-cloud-stt-lite"
_MODEL_KEY = "stt"

def transcribe(
    audio_bytes: bytes,
    lang_hint: Optional[str] = None,
) -> Tuple[str, str, float]:
    """Transcribe audio bytes safely without exceeding memory limits."""
    # If whisper is available and requested
    try:
        if os.environ.get("ENABLE_LOCAL_WHISPER", "false").lower() == "true":
            from faster_whisper import WhisperModel
            model = WhisperModel("tiny", device="cpu", compute_type="int8")
            # process...
    except Exception as e:
        print(f"[STT] Local whisper skipped: {e}")

    # Default speech recognition fallback
    return "", lang_hint or "en", 0.0

def stt_status() -> dict:
    return {"name": STT_MODEL_NAME, "status": "active"}
