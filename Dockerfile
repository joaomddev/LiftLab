# Dockerfile for Barbell Path Tracker API

FROM python:3.11-slim

# Install system dependencies for OpenCV
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libsm6 \
    libxext6 \
    libxrender1 \
    libgomp1 \
    ffmpeg \
    curl \
    && rm -rf /var/lib/apt/lists/*

# Set working directory
WORKDIR /app

# Copy requirements first for better caching
COPY requirements.txt .

# Install Python dependencies
RUN pip install --no-cache-dir -r requirements.txt

# Copy application code
COPY app/ ./app/

# Create output directory
RUN mkdir -p /tmp/barbell_tracker_output

# Set environment variables
ENV PYTHONUNBUFFERED=1
ENV PYTHONDONTWRITEBYTECODE=1
ENV PORT=8000

# Backblaze B2 Storage (values injected at deploy time via Railway Variables)
ENV B2_APPLICATION_KEY_ID=""
ENV B2_APPLICATION_KEY=""
ENV B2_BUCKET_ID=""
ENV B2_BUCKET_NAME=""
ENV B2_BUCKET_URL=""
ENV B2_S3_ENDPOINT="https://s3.eu-central-003.backblazeb2.com"

# Expose port
EXPOSE 8000

# Health check
HEALTHCHECK --interval=30s --timeout=15s --start-period=15s --retries=5 \
    CMD curl -f http://localhost:8000/health || exit 1

# Run the application (Railway sets PORT env variable)
# 1 uvicorn worker: heavy MediaPipe/OpenCV jobs are offloaded to a thread-pool
# inside the app, so a single process is more stable under memory pressure.
# Increase --timeout-keep-alive to survive slow clients / reverse-proxy timeouts.
CMD uvicorn app.main:app --host 0.0.0.0 --port $PORT --workers 1 --timeout-keep-alive 300 --limit-concurrency 10 --timeout-graceful-shutdown 30
