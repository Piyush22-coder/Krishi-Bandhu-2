# 🧅 Krishi Bandhu — Onion Farming AI Assistant (V3 Lite)

A lightweight, bilingual (English + Marathi) AI assistant for onion farming.
Optimized for low-memory cloud environments (e.g., Render free tier, <512MB RAM) using a hybrid API/extractive fallback architecture.

---

## 🤖 Architecture (V3 Lite)

The system has been migrated from a heavy local GGUF deployment to a ultra-lightweight **V3 Lite** architecture.

| Layer | Technology | Notes |
|---|---|---|
| **Knowledge Base** | 14 local text files | Dynamically chunked into memory. |
| **Retrieval** | Lexical Overlap Matching | Fast regex-based matching instead of heavy vector embeddings. |
| **LLM Engine** | Gemini API / Groq API | Falls back to an **Extractive Grounded Synthesizer** (0 MB RAM) if API keys are absent. |
| **Speech-to-Text (STT)** | IndicConformer / Whisper | Handles Marathi and English audio input. |
| **Text-to-Speech (TTS)** | IndicF5 / edge-tts | Generates spoken responses. |
| **Decision Models** | Random Forest / Decision Tree | Analyzes climate risk and diagnoses diseases via Scikit-learn. |

> **Note:** The advanced V2 hybrid RAG components (ChromaDB, BGE-M3 embeddings, Cross-Encoder reranking, and Roman-Marathi expansion) are preserved in the `backend/rag/` directory but are currently bypassed in favor of the lightweight pipeline in `chatbot.py`.

---

## 🚀 Features

- **Bilingual Chat:** Ask questions in English or Marathi. The system detects the language and responds appropriately.
- **Zero-Dependency Fallback:** If cloud APIs fail or are unconfigured, the system uses a regex-based extractive synthesizer to pull answers directly from the context files, requiring almost zero RAM.
- **Disease & Risk Prediction:** Separate endpoints for predicting diseases based on symptoms and forecasting climate-based risks.
- **Voice Support:** Built-in STT and TTS endpoints for a fully voice-interactive experience.

---

## 📦 Installation & Setup

### Option 1: Docker (Recommended for Cloud)

```bash
# Build the image
docker build -t krishi-bandhu -f backend/Dockerfile .

# Run the container
docker run --rm -p 8002:8002 \
  -e HOST=0.0.0.0 \
  -e PORT=8002 \
  -e GEMINI_API_KEY=your_key_here \
  -e ALLOWED_ORIGINS=http://localhost:5500 \
  krishi-bandhu
```

### Option 2: Direct Python Run

```bash
# Clone the repository
git clone <repo-url>
cd krishibandhu/backend

# Install dependencies
pip install -r requirements.txt

# Set up environment variables
cp .env.example .env
# Edit .env and add GEMINI_API_KEY or GROQ_API_KEY if desired

# Start the server
python server.py
```

---

## 🌐 Environment Variables

| Variable | Default | Description |
|---|---|---|
| `HOST` | `0.0.0.0` | Bind address |
| `PORT` | `8002` | HTTP port |
| `GEMINI_API_KEY` | (empty) | Google Gemini API key for fast cloud inference |
| `GROQ_API_KEY` | (empty) | Groq API key for Llama 3 inference |
| `ALLOWED_ORIGINS` | `*` | Comma-separated origins for prod CORS; `*` for dev |
| `STT_CONFIDENCE_THRESHOLD`| `0.4` | Minimum confidence for STT output |
| `STT_MAX_UPLOAD_BYTES` | `5242880` | 5 MB max upload for `/api/stt` |

---

## 🔌 API Endpoints

| Endpoint | Method | Description |
|---|---|---|
| `/` | GET | System status and available models |
| `/api/chat` | POST | Main chat endpoint (`{"message": "...", "language": "auto"}`) |
| `/api/stt` | POST | Upload audio for Speech-to-Text |
| `/api/tts` | POST | Generate audio from Text |
| `/api/predict-disease`| POST | Submit symptom checkboxes for disease diagnosis |
| `/api/predict-risk` | POST | Submit climate data (temp, humidity, rainfall) for risk assessment |
| `/api/clear-history` | POST | Clear active session memory |

---

## 📚 Knowledge Base Topics
The system grounds its answers using 14 specific documents located in `data/`:
Climate & Soil, Seasons, Onion Varieties, Nursery Management, Field Preparation, Transplanting, Fertilizers, Weeding, Irrigation, Cropping Systems, Intercropping, Pests & Diseases, Grading, and Storage.