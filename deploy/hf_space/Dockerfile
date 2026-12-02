# Dockerfile untuk Hugging Face Space (gratis, CPU basic): REST API + demo Gradio + Grad-CAM.
#
# Space cukup berisi 2 file: README.md (metadata, salin dari deploy/hf_space/README.md) dan
# Dockerfile ini. Tidak perlu menyalin kode atau model ke Space:
#   - kode dipasang langsung dari GitHub (KATARAK_REF = branch, tag, atau SHA commit);
#   - model.pt diunduh dari GitHub Release saat container start, lalu SHA-256-nya diverifikasi.
# Tutorial langkah demi langkah: docs/TUTORIAL_DEPLOY.md
FROM python:3.11-slim

ENV PIP_NO_CACHE_DIR=1 \
    PYTHONUNBUFFERED=1 \
    GRADIO_ANALYTICS_ENABLED=False

# opencv-python-headless butuh libglib; libgomp untuk torch CPU; curl untuk healthcheck.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libglib2.0-0 libgomp1 curl \
    && rm -rf /var/lib/apt/lists/*

# Torch CPU-only (±200 MB, bukan build CUDA ±2 GB). Layer terpisah agar ter-cache.
RUN pip install torch torchvision --index-url https://download.pytorch.org/whl/cpu

# Ganti ke tag/SHA commit agar Space tidak berubah saat main berubah (lebih reproducible).
ARG KATARAK_REPO=https://github.com/HioSlebeww/Projek-Katarak-Detection
ARG KATARAK_REF=main
RUN pip install "katarak[serve] @ ${KATARAK_REPO}/archive/${KATARAK_REF}.tar.gz"

# HF Spaces menjalankan container sebagai UID 1000.
RUN useradd -m -u 1000 user
USER user
ENV HOME=/home/user \
    KATARAK_CACHE=/home/user/.cache/katarak \
    KATARAK_MODEL_URL=https://github.com/HioSlebeww/Projek-Katarak-Detection/releases/download/model-v3-cnn-masked/model.pt \
    KATARAK_MODEL_SHA256=61f89bf41ec9fcf7063629e9698d6f4339394564ef32a38a9f0ce52477a96dbc

WORKDIR /home/user
EXPOSE 7860
HEALTHCHECK --interval=30s --timeout=5s --start-period=120s \
    CMD curl -fs http://localhost:7860/health || exit 1
CMD ["katarak", "serve", "--host", "0.0.0.0", "--port", "7860", "--preload"]
