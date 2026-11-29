# Katarak Detection — REST API + demo web (CPU). Kompatibel dengan Hugging Face Spaces (Docker).
#
#   docker build -t katarak .
#   docker run -p 7860:7860 -v $PWD/artifacts/v3_cnn_masked/model.pt:/models/model.pt:ro \
#       -e KATARAK_MODEL_PATH=/models/model.pt katarak
#   # atau unduh model saat start:
#   docker run -p 7860:7860 -e KATARAK_MODEL_URL=<url model.pt> -e KATARAK_MODEL_SHA256=<sha> katarak
#
# Buka http://localhost:7860 (demo) · /docs (Swagger) · /health · POST /predict
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False

# opencv-python-headless butuh libglib; libgomp untuk torch CPU.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Torch CPU-only (±200 MB, bukan build CUDA ±2 GB). Layer terpisah agar ter-cache.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

WORKDIR /app
COPY pyproject.toml README.md LICENSE ./
COPY src ./src
RUN pip install ".[serve]"

# HF Spaces menjalankan container sebagai UID 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    KATARAK_CACHE=/home/user/.cache/katarak

EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s \
    CMD curl -fs http://localhost:7860/health || exit 1
CMD ["katarak", "serve", "--host", "0.0.0.0", "--port", "7860", "--preload"]
