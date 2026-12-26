FROM node:24-bookworm-slim AS ui
WORKDIR /web
COPY frontend/package.json ./
RUN npm install
COPY frontend/src src
COPY frontend/tsconfig.json frontend/vite.config.ts frontend/index.html ./
RUN npm run build

FROM python:3.11-slim
WORKDIR /app
RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg libsndfile1 libgomp1 && rm -rf /var/lib/apt/lists/*
COPY backend/requirements.txt .
RUN pip install --no-cache-dir torch==2.6.0 torchaudio==2.6.0 --index-url https://download.pytorch.org/whl/cpu && pip install --no-cache-dir -r requirements.txt
COPY backend backend
COPY ml ml
COPY scripts scripts
COPY dataset/sentences.csv dataset/sentences.csv
COPY --from=ui /web/dist frontend/dist
ENV SWAR_DATA=/data
EXPOSE 8000
CMD ["python","-m","uvicorn","backend.main:app","--host","0.0.0.0","--port","8000"]
