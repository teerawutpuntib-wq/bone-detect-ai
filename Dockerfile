FROM python:3.12-slim

# Minimal system libraries for OpenCV headless, Pillow, and fetching model weights
RUN apt-get update && apt-get install -y --no-install-recommends \
    curl \
    libgl1 \
    libglib2.0-0 \
    && rm -rf /var/lib/apt/lists/*

# Optimize memory footprint for 512 MB free cloud containers (Render / Koyeb)
ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    MALLOC_ARENA_MAX=2 \
    ORT_INTRA_THREADS=1 \
    OMP_NUM_THREADS=1 \
    PORT=10000 \
    MODEL_URL="https://huggingface.co/Teerawat2548/bone-detect-ai-model/resolve/main/best.onnx"

WORKDIR /app

COPY requirements-render.txt ./requirements.txt
RUN pip install --no-cache-dir -r requirements.txt

# Bake lightweight ONNX model into the image so cold starts are fast (~2-3s)
RUN curl -fsSL "$MODEL_URL" -o /app/best.onnx

COPY main.py index.html Webapplication_Detection.html ./

RUN mkdir -p /app/data && chmod 777 /app/data

EXPOSE 10000

CMD ["sh", "-c", "uvicorn main:app --host 0.0.0.0 --port ${PORT:-10000} --workers 1"]
