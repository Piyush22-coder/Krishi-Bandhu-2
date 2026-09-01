# 🧅 Krishi Bandhu — Onion Farming AI Assistant (V2)

Local-first, bilingual (English + Marathi) RAG pipeline for onion farming.
CPU-only (Intel i5-12450H, 15.7 GB RAM). No GPU. No API keys (fully offline except edge-tts TTS).

---

## 🤖 Architecture

The system is a **local RAG (Retrieval-Augmented Generation) pipeline** with the following layers:

| Layer | Technology | Notes |
|---|---|---|
| **Knowledge Base** | 14 text files (climate, soil, varieties, nursery, etc.) | 266 chunks via ChromaDB |
| **Embeddings** | `BAAI/bge-m3` (multilingual, CPU-optimized) | `EN_LLM_MODEL` / `EMBEDDING_MODEL` env |
| **Retrieval** | BM25 + BGE-M3 weighted RRF (Reciprocal Rank Fusion) | `bm25_k=20`, `semantic_k=30`, `semantic_boost=3.0` |
| **Reranker** | `BAAI/bge-reranker-v2-m3` CrossEncoder (optional) | `RERANKER=cross|none|auto` env; `auto` skips when fusion scores are strong |
| **English LLM** | `Qwen2.5-1.5B-Instruct` GGUF (q4_k_m) | `EN_LLM_FILE`, `EN_LLM_MODEL` env |
| **Marathi translation** | `Indic-gemma-2b-SFT-Navarasa-2.0` GGUF (q4_k_m) | `MR_LLM_FILE`, `MR_LLM_MODEL` env; output guarded by `mr_quality.py` |
| **STT** | `faster-whisper` small int8 | `STT_MODEL_SIZE=small`, `STT_CONFIDENCE_THRESHOLD=0.4` |
| **TTS** | `edge-tts` neural voices | `TTS_VOICE_MR` / `TTS_VOICE_EN` env; network-dependent; cached on disk |
| **Decision Models** | Random Forest (climate risk) + Decision Tree (disease) | `ml_models/disease_decision_tree.py`, `risk_random_forest.py` |

### Language Routing

- **English** (`language=en` or auto-detected): Qwen2.5 answers directly in English using RAG context.
- **Marathi** (`language=mr` or auto-detected): Qwen2.5 produces a grounded English answer, then **`_translate_mr`** routes through the Navarasa SFT model with a **quality guard** (markers + content-retention + repetition-spam check). On guard rejection, the **correct grounded English answer** is returned instead of unsafe Marachi.
- **Roman-Marathi** (Latin-script, e.g. `kandya sathi kiti khat dyawe?`): Query expansion module (`roman_mr_expand.py`) maps terms → English for retrieval; reranker then ranks.

### Why the Model Stack Changed

| Model | Previous | Current | Reason |
|---|---|---|---|
| **Marathi translation** | Raw Navarasa prompt (`Translate to Marathi.`) | Navarasa + quality guard + English fallback | Navarasa on CPU produces Hindi-dominant text, wrong-crop substitutions, and hallucinated content. The guard catches the worst failures and falls back to correct English. |
| **English LLM** | May have included Groq/Gemini keys | `Qwen2.5-1.5B-Instruct` GGUF (local, non-gated) | Removed all external API keys (GROQ, Gemini, Grok) during migration; local-only config. |
| **Reranker** | Always `cross` (expensive) | `RERANKER=cross|none|auto` env | `auto` mode skips reranker when fusion RRF scores show strong top-1 separation, saving 20-34s CPU latency on Marathi queries. |

### Performance (V2 Evaluation, 80 questions)

| Metric | Value |
|---|---|
| **Retrieval accuracy** | 68.6% (48/70 in-domain) — unchanged from baseline |
| **Domain guard FN** | **0** (was 1; weather leak fixed) |
| **Marathi quality** | Guard catches bad outputs; fallback to correct English |
| **Latency (avg, warm server)** | ~9-12s (depends on model warmup) |
| **English avg latency** | ~7.6s |
| **Marathi avg latency** | ~17.3s (dominated by two-model pipeline + reranker) |
| **Roman-Marathi retrieval** | 3/6 → ~5/6 with query expansion |

### ⚠️ Known Limitations (honest, not marketing)

- **Marathi output**: Not fully "local" in the sense of perfect native generation. The Navarasa SFT model on CPU sometimes produces Hindi-dominant text, wrong-crop substitutions (`onion → आलू`), or hallucinated information. The quality guard mitigates this by rejecting unsafe outputs and returning the correct English answer.
- **TTS**: `edge-tts` is network-dependent ("local-first AI architecture with network-dependent TTS").
- **Roman-Marathi retrieval**: Still ~1/6 miss rate even after expansion; the nursery/planting-time question is a known limitation.
- **No GPU support**: Tested and working on CPU-only (Intel i5-12450H). No CUDA acceleration.
- **Temperature sensitivity**: `LLM_TEMPERATURE=0.3` / `LLM_TOP_P=0.9` / `LLM_REPEAT_PENALTY=1.3` are tuned for stability; higher values increase creativity but also hallucination.

### 📦 Installation

#### Option 1: Docker (recommended)

```bash
# Build
docker build -t krishi-bandhu -f backend/Dockerfile .

# Run
docker run --rm -p 8002:8002 \
  -e HOST=0.0.0.0 \
  -e PORT=8002 \
  -e DEVICE=cpu \
  -e ALLOWED_ORIGINS=http://localhost:5500 \  # comma-separated for prod
  krishi-bandhu
```

Or use `docker-compose.yml`:

```bash
docker-compose up --build
```

#### Option 2: Direct Python

```bash
# Clone + install
git clone <repo-url>
cd krishibandhu
cd backend
pip install -r requirements.txt

# Start (models load lazily on first request)
python server.py
# Then visit http://127.0.0.1:8002
```

#### Option 3: Manual (no Docker)

```bash
# Install system deps
apt-get install -y ffmpeg libgomp1

# Install Python deps
pip install -r requirements.txt

# Run
python server.py
```

### 🌐 Environment Variables

Copy `backend/.env.example` to `backend/.env` and adjust:

| Variable | Default | Description |
|---|---|---|
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `8002` | HTTP port |
| `DEVICE` | `cpu` | `cpu` or `cuda` (untested) |
| `ALLOWED_ORIGINS` | `*` | Comma-separated origins for prod; `*` for dev only |
| `EN_LLM_MODEL` | `Qwen2.5-1.5B-Instruct` | English model filename (in `backend/models/llm_models/`) |
| `EN_LLM_FILE` | `qwen2.5-1.5b-instruct-q4_k_m.gguf` | |
| `MR_LLM_MODEL` | `Indic-gemma-2b-SFT-Navarasa-2.0` | Marathi model filename |
| `MR_LLM_FILE` | `Q4_K_M.gguf` | |
| `STT_MODEL_SIZE` | `small` | `small` or `base` |
| `STT_BEAM_SIZE` | `1` | Beam size for Whisper |
| `STT_CONFIDENCE_THRESHOLD` | `0.4` | Minimum confidence for STT output |
| `STT_MAX_UPLOAD_BYTES` | `5242880` | 5 MB max upload for /api/stt |
| `LLM_MAX_NEW_TOKENS` | `256` | Max generation tokens |
| `LLM_TEMPERATURE` | `0.3` | Generation temperature |
| `LLM_TOP_P` | `0.9` | Top-p sampling |
| `LLM_REPEAT_PENALTY` | `1.3` | Repeat penalty |
| `RERANKER` | `cross` | `cross|none|auto` |
| `RERANK_AUTO_STRONG` | `0.03` | Top-1 fusion score threshold for `auto` mode |
| `RERANK_AUTO_GAP` | `0.005` | Top1-top2 gap threshold for `auto` mode |
| `TTS_VOICE_MR` | `mr-IN-ManoharNeural` | Marathi voice |
| `TTS_VOICE_EN` | `en-IN-PrabhatNeural` | English voice |
| `EMBEDDING_MODEL` | (internal) | Auto-detected from `EN_LLM_MODEL` |
| `MODEL_CACHE_DIR` | `backend/models/model_cache/` | Cache directory |

### 🔌 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | Root — service status + model info |
| `/health` | GET | Liveness probe: always returns 200 `{status: "ok"}` |
| `/ready` | GET | Readiness probe: 200 when models loaded, 503 until ready; checks embeddings + LLM_en + LLM_mr + chromaDB |
| `/api/models/status` | GET | Model registry: device, uptime, loaded model names |
| `/api/chat` | POST | Main chat: `{"message": "...", "language": "auto"}` → returns answer, language, intent, sources, latency |
| `/api/stt` | POST | Speech-to-text: `multipart/form-data audio file` → `{"text", "language", "confidence"}` |
| `/api/tts` | POST | Text-to-speech: `{"text": "...", "language": "mr"|"en"}` → 24kHz WAV audio blob |
| `/api/predict-disease` | POST | Disease prediction from 8 symptom checkboxes |
| `/api/predict-risk` | POST | Climate risk prediction (temp, humidity, rainfall, season) |
| `/api/clear-history` | POST | Clear conversation session memory |

### 🐛 Troubleshooting

| Symptom | Fix |
|---|---|
| `/ready` returns 503 | Models are still loading (first request triggers lazy load). Wait ~30-60s for GGUF + embeddings to warm up. |
| Marathi answers are Hindi-dominant | This is the model limitation. The guard catches the worst cases and falls back to English. |
| STT fails on WAV files | Ensure audio is 16kHz mono. Use the `/api/stt` endpoint which handles resampling internally. |
| CORS blocking frontend requests | Set `ALLOWED_ORIGINS` to your frontend origin (e.g. `http://localhost:5500`). Default `*` allows all origins (dev only). |
| Docker build fails on `llama-cpp-python` | Ensure `apt-get install -y ffmpeg libgomp1` ran first (see Dockerfile). |
| `/api/chat` returns `out_of_domain` for simple onion questions | Check `RERANKER` env and retrieval logs. The domain guard may be rejecting an in-domain query accidentally — verify with `/api/models/status` and adjust `OFFTOPIC_WEATHER` in `backend/voice/language.py`. |
| Models not loading after restart | Ensure `backend/models/llm_models/` and `backend/chroma_db/` directories exist and contain the expected files. They're gitignored but should be present on disk. |

### 📚 Data Files (14 Knowledge Base Categories)

| # | File | Topic |
|---|---|---|
| 01 | `01_climate_and_soil.txt` | Climate, soil pH, texture |
| 02 | `02_seasons.txt` | Kharif, Rabi, sowing times |
| 03 | `03_onion_varieties.txt` | Varieties, seed rates |
| 04 | `04_nursery.txt` | Nursery preparation, transplanting |
| 05 | `05_field_preparation.txt` | Land prep, leveling |
| 06 | `06_transplanting.txt` | Transplanting depth, spacing |
| 07 | `07_fertilizers.txt` | FYM, nitrogen, phosphorus, potash, vermicompost |
| 08 | `08_weeding.txt` | Weed control, herbicides |
| 09 | `09_irrigation.txt` | Irrigation intervals, drip/sprinkler |
| 10 | `10_cropping_system.txt` | Intercropping, crop rotation |
| 11 | `11_intercropping.txt` | Mixed cropping patterns |
| 12 | `12_pests_and_diseases.txt` | Thrips, blight, diseases, pesticides |
| 13 | `13_grading.txt` | Grading, sorting, packaging |
| 14 | `14_storage.txt` | Storage conditions, curing, shelf life |

### 📄 License

This project is built for academic and agricultural advisory purposes. All models are non-gated, Apache/Gemma-terms licensed, and quantized for CPU inference. No API keys are stored in the repository; the local pipeline is fully offline except for edge-tts TTS (network-dependent).

---

**Built with** ❤️ for onion farmers. Questions? Open an issue or check the [Wiki](https://github.com/your-org/krishibandhu/wiki).  