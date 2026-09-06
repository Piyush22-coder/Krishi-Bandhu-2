import sys
if sys.stdout.encoding.lower() != 'utf-8':
    sys.stdout.reconfigure(encoding='utf-8')

import os
from typing import Optional, List, Dict

from fastapi import FastAPI, HTTPException, UploadFile, File
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import Response
from pydantic import BaseModel

# New local model stack
from models import model_manager
from rag.ingest import init_vector_db
from models.stt import transcribe, stt_status
from models.tts import synthesize, tts_status
from models.embeddings import model_name as embedding_model_name
from models.llm import llm_status

# Import ML Models (unchanged)
from ml_models.disease_decision_tree import predict_disease
from ml_models.risk_random_forest import predict_risk

# Chatbot orchestration (local-first, with legacy fallback)
from chatbot import process_chatbot_request, clear_session

app = FastAPI(
    title="Onion AI Assistant RAG Backend API",
    description="Local RAG Pipeline (BGE-M3 + BM25 + ChromaDB + local LLM) + IndicConformer STT + IndicF5 TTS",
    version="3.0.0"
)

# CORS: allow Vercel frontend, local development, and configured origins.
_allowed_origins_env = os.environ.get("ALLOWED_ORIGINS", "*").strip()
_allowed_origins = [o.strip() for o in _allowed_origins_env.split(",") if o.strip()] or ["*"]

app.add_middleware(
    CORSMiddleware,
    allow_origins=_allowed_origins,
    allow_credentials=bool(_allowed_origins != ["*"]),
    allow_methods=["*"],
    allow_headers=["*"],
    expose_headers=["*"],
)

# ---------------- Request Models ----------------

class Phase6ChatRequest(BaseModel):
    message: Optional[str] = None
    query: Optional[str] = None
    language: Optional[str] = "auto"
    lang: Optional[str] = "en"
    session_id: Optional[str] = "default"

class SymptomRequest(BaseModel):
    curling_leaves: Optional[int] = 0
    yellow_mottling: Optional[int] = 0
    purple_brown_spots: Optional[int] = 0
    spindle_spots_pink_border: Optional[int] = 0
    twisted_elongated_neck: Optional[int] = 0
    seedling_topple_water_soaked: Optional[int] = 0
    diamond_straw_lesions: Optional[int] = 0
    silvery_white_patches: Optional[int] = 0

class ClimateRiskRequest(BaseModel):
    temp_c: float
    humidity_pct: float
    rainfall_mm: float
    season_code: Optional[int] = 0  # 0: Kharif, 1: Late Kharif, 2: Rabi
    waterlogged: Optional[int] = 0

# ---------------- Endpoints ----------------

@app.get("/")
def root():
    return {
        "status": "online",
        "service": "Onion AI Assistant RAG Backend",
        "rag_engine": "BM25 + BGE-M3 + ChromaDB + Local LLM",
        "llm": f"{llm_status()['en_model']} / {llm_status()['mr_model']}",
        "embedding": embedding_model_name(),
        "stt": stt_status()["name"],
        "tts": tts_status()["name"],
        "ml_models": [
            "Decision Tree (Disease Diagnosis)",
            "Random Forest (Climate Risk Outbreak)"
        ]
    }

@app.get("/api/models/status")
def models_status():
    return model_manager.status()

@app.get("/health")
def health():
    """Liveness probe: process is up and serving. No heavy checks."""
    return {"status": "ok", "service": "onion-ai-backend"}

@app.get("/ready")
def ready():
    """Readiness probe: critical runtime dependencies are loaded."""
    from fastapi.responses import JSONResponse
    from chatbot import _rag_initialized, initialize_rag
    try:
        initialize_rag()
        checks = {
            "rag_initialized": _rag_initialized,
            "ollama_running": True
        }
        ready_ok = _rag_initialized
        payload = {"status": "ready" if ready_ok else "not_ready", "checks": checks}
        code = 200 if ready_ok else 503
        return JSONResponse(status_code=code, content=payload)
    except Exception as e:
        return JSONResponse(
            status_code=503,
            content={"status": "error", "checks": {}, "detail": str(e)},
        )

def _process_chat_impl(req: Phase6ChatRequest):
    user_msg = (req.message or req.query or "").strip()
    if not user_msg:
        raise HTTPException(status_code=400, detail="Query message cannot be empty")

    requested_lang = (
        req.language
        if req.language and req.language != "auto"
        else (req.lang if req.lang != "en" else "auto")
    )

    result = process_chatbot_request(
        query=user_msg,
        lang=requested_lang,
        session_id=req.session_id or "default"
    )

    return {
        "answer"          : result.get("answer", ""),
        "language"        : result.get("language", result.get("detected_lang", "en")),
        "detected_lang"   : result.get("detected_lang", "en"),
        "intent"          : result.get("intent", "general"),
        "confidence"      : result.get("confidence", 0.0),
        "sources"         : result.get("sources", []),
        "chunks_retrieved": result.get("chunks_retrieved", 0),
        "found_kb_match"  : result.get("found_kb_match", False),
        "llm"             : result.get("llm", "offline"),
        "llm_name"        : result.get("llm_name"),
        "session_id"      : result.get("session_id", req.session_id or "default")
    }

@app.post("/chat")
def chat_endpoint_direct(req: Phase6ChatRequest):
    return _process_chat_impl(req)

@app.post("/api/chat")
def chat_endpoint_api(req: Phase6ChatRequest):
    return _process_chat_impl(req)

@app.post("/api/clear-history")
def clear_history_endpoint(req: Dict[str, str]):
    session_id = req.get("session_id", "default")
    clear_session(session_id)
    return {"status": "success", "message": f"Session memory for {session_id} cleared"}

@app.post("/api/predict-disease")
def disease_prediction_endpoint(req: SymptomRequest):
    symptoms = req.dict()
    result = predict_disease(symptoms)
    return result

@app.post("/api/predict-risk")
def risk_prediction_endpoint(req: ClimateRiskRequest):
    result = predict_risk(
        temp_c=req.temp_c,
        humidity_pct=req.humidity_pct,
        rainfall_mm=req.rainfall_mm,
        season_code=req.season_code,
        waterlogged=req.waterlogged
    )
    return result

# ---------------- Speech Endpoints ----------------

@app.post("/api/stt")
async def stt_endpoint(audio: UploadFile = File(...), lang: str = "auto"):
    max_bytes = int(os.environ.get("STT_MAX_UPLOAD_BYTES", "5242880"))  # 5 MB default
    audio_bytes = b""
    try:
        chunk = await audio.read(max_bytes + 1)
        audio_bytes = chunk if len(chunk) <= max_bytes else b""
    except Exception as e:
        print(f"[STT] read failed: {e}")
        return {"error": "speech_recognition_failed", "text": "", "language": "en", "confidence": 0.0}

    if not audio_bytes or len(audio_bytes) < 44:
        return {"error": "speech_recognition_failed", "text": "", "language": "en", "confidence": 0.0}
    if len(audio_bytes) > max_bytes:
        print(f"[STT] upload too large ({len(audio_bytes)} bytes > {max_bytes})")
        return {"error": "audio_too_large", "text": "", "language": "en", "confidence": 0.0}

    # Reject non-audio uploads early: WAV starts with 'RIFF', MP3 with 'ID3' or 0xFFEx, WebM with 'WebM'.
    try:
        header = audio_bytes[:12]
        is_audio = (
            header.startswith(b"RIFF")
            or header.startswith(b"ID3")
            or (len(header) > 2 and header[0] == 0xFF and (header[1] & 0xE0) == 0xE0)
            or header.startswith(b"OggS")
            or header.startswith(b"WebM")
            or header.startswith(b"\x1a\x45\xdf\xa3")
        )
        if not is_audio:
            print("[STT] rejected non-audio upload")
            return {"error": "invalid_audio_format", "text": "", "language": "en", "confidence": 0.0}
    except Exception:
        pass

    try:
        text, detected, confidence = transcribe(audio_bytes, lang_hint=lang if lang in ("mr", "en") else None)
    except Exception as e:
        print(f"[STT] error: {e}")
        return {"error": "speech_recognition_failed", "text": "", "language": "en", "confidence": 0.0}

    if confidence < float(os.environ.get("STT_CONFIDENCE_THRESHOLD", "0.4")):
        return {
            "error": "low_confidence",
            "text": text,
            "language": detected,
            "confidence": confidence,
            "message_en": "I couldn't understand the audio clearly. Please try again.",
            "message_mr": "आवाज ओळखता आला नाही. कृपया पुन्हा प्रयत्न करा.",
        }
    return {"text": text, "language": detected, "confidence": confidence}

@app.post("/api/tts")
def tts_endpoint(payload: dict):
    text = (payload.get("text") or "").strip()
    language = payload.get("language", "mr")
    if not text:
        raise HTTPException(status_code=400, detail="text is required")
    if len(text) > 1000:
        text = text[:1000]

    try:
        wav_bytes = synthesize(text, language)
    except Exception as e:
        print(f"[TTS] error: {e}")
        wav_bytes = None

    if not wav_bytes:
        print("[TTS] synthesis failed")
        raise HTTPException(status_code=500, detail={"error": "speech_synthesis_failed"})

    return Response(
        content=wav_bytes,
        media_type="audio/mpeg",
        headers={"Content-Disposition": 'inline; filename="speech.mp3"'},
    )

if __name__ == "__main__":
    import uvicorn
    host = os.environ.get("HOST", "0.0.0.0")
    port = int(os.environ.get("PORT", "8002"))
    print("Initializing LangChain RAG pipeline (fetching DOGR and creating Chroma DB)...")
    from chatbot import initialize_rag
    initialize_rag()
    uvicorn.run(app, host=host, port=port)