FROM python:3.12-slim

# Dependencias de sistema para opencv y rawpy
RUN apt-get update && apt-get install -y \
    libgl1 \
    libglib2.0-0 \
    libgomp1 \
    libraw-dev \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Pre-descargar el modelo de InsightFace para que no lo baje en cada arranque
RUN python -c "from insightface.app import FaceAnalysis; a = FaceAnalysis(name='buffalo_sc', providers=['CPUExecutionProvider']); a.prepare(ctx_id=0, det_size=(640,640))"

COPY . .

EXPOSE 5050
CMD ["python", "app.py"]
