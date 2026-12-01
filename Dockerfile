FROM python:3.12-slim

RUN apt-get update \
    && apt-get install -y --no-install-recommends ffmpeg \
    && rm -rf /var/lib/apt/lists/*

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HUB_DISABLE_TELEMETRY=1 \
    TOKENIZERS_PARALLELISM=false \
    DATA_DIR=/data

WORKDIR /app

# CPU-only PyTorch (~200 MB instead of several GB of CUDA libraries)
RUN pip install --no-cache-dir torch==2.15.0 torchaudio==2.11.0 \
        --index-url https://download.pytorch.org/whl/cpu

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir --no-deps f5-tts==1.2.0 demucs==4.1.0

COPY bot ./bot

# Cloned voices and the models (~4 GB, downloaded on first start) live in /data — mount a
# persistent volume there (docker run -v ...:/data, or a Railway Volume) so they survive
# restarts and redeploys. No VOLUME directive: Railway rejects it.

CMD ["python", "-m", "bot"]
