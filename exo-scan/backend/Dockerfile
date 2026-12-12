FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app:/app/backend \
    EXO_SCAN_DATA_DIR=/app/data

WORKDIR /app

COPY backend/requirements.txt /app/backend/requirements.txt
COPY ml/requirements.txt /app/ml/requirements.txt
RUN pip install --no-cache-dir --upgrade pip && \
    pip install --no-cache-dir -r /app/backend/requirements.txt -r /app/ml/requirements.txt

COPY backend /app/backend
COPY ml /app/ml
COPY data/targets_seed.json /app/data/targets_seed.json

RUN mkdir -p /app/data/raw /app/data/processed

WORKDIR /app/backend
EXPOSE 8000

CMD ["sh", "-c", "if [ -n \"${DATABASE_URL:-}\" ]; then python -m alembic upgrade head; fi && uvicorn app.main:app --host 0.0.0.0 --port ${PORT:-8000}"]
