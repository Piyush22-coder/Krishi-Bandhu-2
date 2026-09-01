"""Text-to-Speech via edge-tts (Microsoft neural voices, no API key).

ai4bharat/IndicF5 is gated and requires a GPU (F5-TTS is not CPU-viable),
so we use edge-tts neural voices:
  - Marathi: mr-IN-ManoharNeural
  - English: en-IN-PrabhatNeural (clear Indian English) / en-US fallback

edge-tts is a free HTTP TTS (no API key). Synthesized audio is cached on
disk so repeated strings are instant. Returns 24 kHz WAV bytes.
"""
import asyncio
import io
import os
import time
from pathlib import Path
from typing import Optional

TTS_CACHE_DIR = Path(__file__).resolve().parent.parent / "tts_cache"

_VOICES = {
    "mr": os.environ.get("TTS_VOICE_MR", "mr-IN-ManoharNeural"),
    "en": os.environ.get("TTS_VOICE_EN", "en-IN-PrabhatNeural"),
}

# Reference voices (kept for the original IndicF5 engine; harmless here)
VOICES_DIR = Path(__file__).resolve().parent.parent / "voices"
_REFERENCE = {
    "mr": (VOICES_DIR / "marathi" / "reference.wav", VOICES_DIR / "marathi" / "reference.txt"),
    "en": (VOICES_DIR / "english" / "reference.wav", VOICES_DIR / "english" / "reference.txt"),
}


def _cache_path(text: str, lang: str) -> Path:
    import hashlib

    key = hashlib.sha256(f"{lang}:{text}".encode("utf-8")).hexdigest()[:24]
    return TTS_CACHE_DIR / f"{key}.wav"


def _save_wav(audio_bytes: bytes, path: Path) -> bytes:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(audio_bytes)
    return audio_bytes


def synthesize(text: str, language: str) -> Optional[bytes]:
    """Synthesize `text` in `language`. Returns 24 kHz WAV bytes or None."""
    lang = "mr" if language == "mr" else "en"
    cache = _cache_path(text, lang)
    if cache.exists():
        return cache.read_bytes()

    start = time.time()
    try:
        import edge_tts
        import numpy as np
        import soundfile as sf

        voice = _VOICES[lang]

        async def _gen():
            communicate = edge_tts.Communicate(text, voice)
            chunks = b""
            async for chunk in communicate.stream():
                if chunk["type"] == "audio":
                    chunks += chunk["data"]
            return chunks

        mp3_bytes = asyncio.run(_gen())
        if not mp3_bytes:
            print("[TTS] empty synthesis output")
            return None

        # edge-tts outputs MP3; convert to 24 kHz mono WAV for browser playback
        audio, sr = sf.read(io.BytesIO(mp3_bytes), dtype="float32")
        if audio.ndim > 1:
            audio = audio.mean(axis=1)
        buf = io.BytesIO()
        sf.write(buf, audio, samplerate=sr, format="WAV")
        wav = buf.getvalue()
    except Exception as e:
        print(f"[TTS] synthesis error: {e}")
        return None

    print(f"[TTS] lang={lang} voice={voice} latency={time.time() - start:.1f}s text='{text[:50]}'")
    return _save_wav(wav, cache)


def tts_status() -> dict:
    return {"name": "edge-tts", "voices": _VOICES, "loaded": True, "engine": "network"}