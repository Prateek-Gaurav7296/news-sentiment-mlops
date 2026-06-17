# Stage 1 — build dependencies
FROM python:3.11-slim AS builder

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1

RUN pip install uv

WORKDIR /app

COPY requirements.txt .
RUN uv pip install --system --target /app/venv -r requirements.txt


# Stage 2 — runtime image
FROM python:3.11-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH="/app/venv:/app/src"

COPY --from=builder /app/venv /app/venv

WORKDIR /app

COPY src/ src/
COPY api/ api/
COPY data/ data/

RUN useradd --create-home --shell /bin/bash appuser && \
    chown -R appuser:appuser /app
USER appuser

EXPOSE 8000

CMD ["python", "-m", "uvicorn", "api.main:app", "--host", "0.0.0.0", "--port", "8000"]
