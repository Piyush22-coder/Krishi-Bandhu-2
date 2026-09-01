"""Speech-to-Text via faster-whisper (CTranslate2, int8, Marathi + English).

ai4bharat/indic-conformer-600m-multilingual is gated (no HF token), so we use
faster-whisper with the "small" model which supports Marathi and runs on CPU.
Loaded once and reused; handles audio validation, format normalization to
16 kHz mono, and language detection.
"""
import io
import os
import sys
import time
from typing import Optional, Tuple

# Force UTF-8 encoding for Windows console
if sys.platform == "win32":
    import locale
    try:
        sys.stdout.reconfigure(encoding="utf-8")
        sys.stderr.reconfigure(encoding="utf-8")
    except Exception:
        pass

from . import model_manager

STT_MODEL_NAME = "faster-whisper-small"
_STT_SIZE = os.environ.get("STT_MODEL_SIZE", "small")
_STT_BEAM = int(os.environ.get("STT_BEAM_SIZE", "1"))
_MODEL_KEY = "stt"


def get_stt():
    return model_manager.load_model_once(_MODEL_KEY, _load)


def _load():
    from faster_whisper import WhisperModel

    device = "cuda" if model_manager.detect_device() == "cuda" else "cpu"
    model = WhisperModel(
        _STT_SIZE,
        device=device,
        compute_type="int8",
        download_root=str(model_manager.CACHE_DIR / "faster-whisper"),
    )
    model.name = STT_MODEL_NAME
    return model


def _load_audio_to_waveform(audio_bytes: bytes) -> Optional[Tuple[bytes, int]]:
    """Load audio bytes -> (16-bit PCM bytes, 16000 Hz) for faster-whisper."""
    try:
        import numpy as np
        import soundfile as sf

        wav, sr = sf.read(io.BytesIO(audio_bytes), dtype="float32")
        if wav.ndim > 1:
            wav = wav.mean(axis=1)
        if sr != 16000:
            import librosa

            wav = librosa.resample(wav, orig_sr=sr, target_sr=16000)
        # float32 -> int16 PCM
        pcm = (wav * 32767.0).astype(np.int16).tobytes()
        return pcm, 16000
    except Exception as e:
        print(f"[STT] audio load failed: {e}")
        return None, 0


def transcribe(
    audio_bytes: bytes,
    lang_hint: Optional[str] = None,
) -> Tuple[str, str, float]:
    """Transcribe audio bytes -> (text, detected_lang, confidence).

    Returns empty text on failure; never raises.
    """
    start = time.time()
    pcm, sr = _load_audio_to_waveform(audio_bytes)
    if not pcm:
        return "", lang_hint or "en", 0.0

    import numpy as np

    waveform = np.frombuffer(pcm, dtype=np.int16).astype(np.float32) / 32767.0
    duration = len(waveform) / 16000.0

    try:
        model = get_stt()
        # faster-whisper detects language automatically; hint is only used when given
        lang = lang_hint if lang_hint in ("mr", "hi", "en") else None
        segments, info = model.transcribe(
            waveform,
            language=lang,
            beam_size=_STT_BEAM,
            vad_filter=True,
        )
        text = "".join(seg.text for seg in segments).strip()
        detected = info.language or (lang_hint or "en")
        avg_logprob = getattr(info, "avg_logprob", -0.1)

        confidence = 1.0
        min_chars = int(os.environ.get("STT_MIN_TEXT_CHARS", "2"))
        if len(text) < min_chars:
            confidence = 0.0
        elif avg_logprob < -0.5:
            confidence = 0.4
        elif duration > 2 and len(text) < max(2, int(duration / 2)):
            confidence = 0.5
    except Exception as e:
        print(f"[STT] model error: {e}")
        text, detected, confidence = "", lang_hint or "en", 0.0

    try:
        print(f"[STT] lang={detected} duration={duration:.1f}s confidence={confidence:.2f} text='{text[:60]}'")
    except UnicodeEncodeError:
        print(f"[STT] lang={detected} duration={duration:.1f}s confidence={confidence:.2f} text='{text[:60].encode('utf-8', 'replace').decode('utf-8')}'")
    print(f"[STT] elapsed={time.time() - start:.1f}s")
    return text, detected, confidence


def stt_status() -> dict:
    return {"name": STT_MODEL_NAME, "size": _STT_SIZE, "loaded": model_manager.get_model(_MODEL_KEY) is not None}