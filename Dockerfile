# RunMemory server. Build: docker build -t runmemory .   Run: docker run -p 8000:8000 --env-file .env -v runmemory-data:/data runmemory
FROM python:3.12-slim
RUN apt-get update && apt-get install -y --no-install-recommends tesseract-ocr && rm -rf /var/lib/apt/lists/*
WORKDIR /app
COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt
COPY . .
ENV DB_PATH=/data/ledger.db PORT=8000
EXPOSE 8000
CMD ["bash", "scripts/start.sh"]
