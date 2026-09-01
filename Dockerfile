FROM python:3.10-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    HOST=0.0.0.0 \
    PORT=8002

WORKDIR /app

# Minimal system dependencies
RUN apt-get update && apt-get install -y --no-install-recommends \
        ffmpeg \
        curl \
    && rm -rf /var/lib/apt/lists/*

# Install lightweight python dependencies (<512MB RAM)
COPY backend/requirements.txt ./requirements.txt
RUN pip install --upgrade pip \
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
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s --retries=3 \
    CMD curl -fsS http://127.0.0.1:${PORT}/health || exit 1

EXPOSE 8002

# Start server directly
CMD ["sh", "-c", "exec uvicorn server:app --host 0.0.0.0 --port ${PORT:-8002}"]
