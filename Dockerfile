# Vision Vault v2 - container build (NOT verified on this machine: Docker is not installed).
# Build:  docker compose build            (GPU: requires NVIDIA Container Toolkit)
# Run:    docker compose up               -> http://127.0.0.1:8765
FROM node:22-slim AS ui
WORKDIR /ui
COPY frontend/package.json frontend/package-lock.json ./
RUN npm ci
COPY frontend/ ./
RUN npm run build

FROM python:3.11-slim
ENV PYTHONDONTWRITEBYTECODE=1 PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app/backend HF_HOME=/models VV_DATA_DIR=/data VV_IN_CONTAINER=1
RUN apt-get update && apt-get install -y --no-install-recommends libgl1 libglib2.0-0 curl \
    && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements-v2.txt .
RUN pip install --no-cache-dir -r requirements-v2.txt
COPY backend/ backend/
COPY benchmarks/reports/ benchmarks/reports/
COPY --from=ui /ui/dist frontend/dist
# Models are downloaded once into the /models volume (see README.md), then run offline.
VOLUME ["/data", "/models"]
EXPOSE 8765
HEALTHCHECK --interval=30s --timeout=5s --start-period=60s CMD curl -fsS http://127.0.0.1:8765/api/health || exit 1
CMD ["python", "-m", "vision_vault", "serve", "--host", "0.0.0.0", "--port", "8765"]
