FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=8002 \
    DEVICE=cpu \
    CMAKE_ARGS="-DLLAMA_BLAS=OFF"

WORKDIR /app

# System dependencies including C/C++ compiler and build tools
RUN apt-get update && apt-get install -y --no-install-recommends \
        build-essential \
        cmake \
        gcc \
        g++ \
        python3-dev \
        ffmpeg \
        libgomp1 \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Install pre-built CPU wheel for llama-cpp-python and pip dependencies
COPY backend/requirements.txt ./requirements.txt
RUN pip install --upgrade pip setuptools wheel \
    && pip install --no-cache-dir llama-cpp-python --extra-index-url https://abetlen.github.io/llama-cpp-python/whl/cpu \
    && pip install --no-cache-dir -r requirements.txt

# Application code & data
COPY backend/ ./backend/
COPY data/ ./data/

# Create dynamic cache/model/database directories
RUN mkdir -p /app/backend/models/llm_models \
             /app/backend/models/model_cache \
             /app/backend/chroma_db \
             /app/backend/tts_cache

WORKDIR /app/backend

# Healthcheck
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT}/health || exit 1

EXPOSE 8002

# Warm vector DB and start server
CMD ["sh", "-c", "python -c 'from rag.ingest import init_vector_db; init_vector_db()' 2>/dev/null || true; exec uvicorn server:app --host 0.0.0.0 --port ${PORT}"]
