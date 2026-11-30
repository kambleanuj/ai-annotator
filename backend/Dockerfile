# Backend image: FastAPI + SQLAlchemy + PyTorch/Ultralytics (SAM, open-vocabulary detection).
FROM python:3.11-slim-bookworm

# PyTorch wheel index. Default: CPU-only build (much smaller image, works everywhere).
# For an NVIDIA GPU build:  docker compose build --build-arg TORCH_INDEX_URL=https://download.pytorch.org/whl/cu128
ARG TORCH_INDEX_URL=https://download.pytorch.org/whl/cpu

# YOLO_AUTOINSTALL=false: Ultralytics must never pip-install packages at runtime.
# YOLO_CONFIG_DIR: Ultralytics' settings file lives here (not in a user's home),
# and points its weights_dir to /opt/models (see the model download step below).
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    YOLO_AUTOINSTALL=false \
    YOLO_CONFIG_DIR=/opt/ultralytics

WORKDIR /app

# OpenCV (used by Ultralytics) needs these shared libraries.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# PyTorch first, from the chosen index, so Ultralytics doesn't pull the default
# (CUDA) build from PyPI. Separate layer: it is big and rarely changes.
RUN pip install --index-url ${TORCH_INDEX_URL} torch==2.15.0 torchvision==0.29.2

# Install dependencies first so Docker caches this layer between code changes.
COPY requirements.txt requirements-dev.txt ./
RUN pip install -r requirements-dev.txt

# Unprivileged user that runs the app (created before the model download so the
# files can be given to it in the SAME layer; a later chown would copy them).
RUN useradd --create-home --uid 1000 appuser

# Default model weights, baked into the image so the app works offline:
#   SAM 2.1-tiny (click-to-segment), YOLO-World v2-s (auto-label), the CLIP
#   ViT-B/32 text encoder YOLO-World uses to read label names, and YOLO11n
#   (starting point for per-project fine-tuning, 5 MB).
# Step 1 sets Ultralytics' weights_dir (read at import time, hence a separate
# python process for step 2). Other models (SAM_MODEL / DETECTOR_MODEL) are
# downloaded on first use.
RUN mkdir -p /opt/models /opt/ultralytics \
    && python -c "from ultralytics import settings; settings.update({'weights_dir': '/opt/models', 'sync': False})" \
    && python -c "from ultralytics.utils.downloads import attempt_download_asset as d; \
d('/opt/models/sam2.1_t.pt'); d('/opt/models/yolov8s-worldv2.pt'); d('/opt/models/yolo11n.pt'); \
from ultralytics.nn.text_model import build_text_model; build_text_model('clip:ViT-B/32', 'cpu')" \
    && chown -R appuser:appuser /opt/models /opt/ultralytics \
    && ls -laR /opt/models | head -20

# /data is created here (owned by appuser) so the named volume mounted on it
# inherits the right ownership.
RUN mkdir -p /data/media /data/models \
    && chown -R appuser:appuser /data /app

COPY --chown=appuser:appuser . .
RUN chmod +x entrypoint.sh

USER appuser
EXPOSE 8000

HEALTHCHECK --interval=10s --timeout=5s --start-period=20s --retries=5 \
  CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://localhost:8000/api/health').status==200 else 1)"

ENTRYPOINT ["./entrypoint.sh"]
