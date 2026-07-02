# Multi-stage optimized Dockerfile for Hostinger VPS (CPU optimized)
FROM python:3.11-slim

# Set environment variables
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MODEL_PATH="microsoft/VibeVoice-Realtime-0.5B" \
    MODEL_DEVICE=cpu \
    PORT=8000

WORKDIR /app

# Install system dependencies including FFmpeg (required for Edge TTS & audio processing)
RUN apt-get update && apt-get install -y --no-install-recommends \
    ffmpeg \
    git \
    build-essential \
    libsndfile1 \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Install PyTorch CPU first to save massive disk space and RAM on standard VPS
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir torch torchvision torchaudio --index-url https://download.pytorch.org/whl/cpu

# Copy project files
COPY . .

# Install project dependencies
RUN pip install --no-cache-dir -e .

# Create necessary directories for DB and audio exports
RUN mkdir -p /app/demo/web/exports /root/VibeVoice-Exports

EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=10s --start-period=15s --retries=3 \
    CMD curl -f http://localhost:8000/config || exit 1

# Start the VibeVoice Studio application
CMD ["uvicorn", "demo.web.app:app", "--host", "0.0.0.0", "--port", "8000"]
