FROM python:3.12-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    HF_HOME=/app/.cache/huggingface \
    FASTEMBED_CACHE_PATH=/app/.cache/fastembed

RUN apt-get update && apt-get install -y --no-install-recommends \
    build-essential \
    libpq-dev \
    curl \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 brandmind \
    && useradd --uid 10001 --gid brandmind --shell /bin/bash --create-home brandmind

COPY pyproject.toml alembic.ini ./
COPY src ./src
COPY alembic ./alembic
COPY data ./data
COPY scripts ./scripts

RUN pip install --no-cache-dir --upgrade pip \
    && pip install --no-cache-dir . \
    && mkdir -p /app/.cache/huggingface /app/.cache/fastembed \
    && chown -R brandmind:brandmind /app

USER brandmind

EXPOSE 8000

CMD ["sh", "-c", "alembic upgrade head && uvicorn brandmind.main:app --host 0.0.0.0 --port 8000"]
