# GPU-образ: CUDA 12.8 + cuDNN 9 runtime, onnxruntime-gpu 1.26 (собран под CUDA 12.8 / cuDNN 9).
# Нужен драйвер NVIDIA >= 570 на хосте и NVIDIA Container Toolkit.
FROM nvidia/cuda:12.8.1-cudnn-runtime-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive PYTHONUNBUFFERED=1 PIP_NO_CACHE_DIR=1 \
    FS_MODELS_DIR=/app/models FS_DATA_DIR=/tmp/faceswap FS_DEVICE=auto
RUN apt-get update && apt-get install -y --no-install-recommends \
        python3 python3-venv ffmpeg libglib2.0-0 curl ca-certificates \
    && rm -rf /var/lib/apt/lists/*
RUN python3 -m venv /opt/venv
ENV PATH=/opt/venv/bin:$PATH
WORKDIR /app
COPY requirements*.txt ./
# insightface ставим без зависимостей, чтобы он не притянул CPU-onnxruntime и opencv с GUI
RUN pip install -r requirements-gpu.txt && pip install --no-deps insightface==2.1
COPY app ./app
COPY scripts ./scripts
EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s CMD curl -fs http://localhost:8000/api/health || exit 1
CMD ["uvicorn", "app.main:app", "--host", "0.0.0.0", "--port", "8000", "--no-access-log"]
