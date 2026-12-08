FROM python:3.11-slim

WORKDIR /app

# System deps for psycopg2 / lightgbm wheels.
RUN apt-get update && apt-get install -y --no-install-recommends gcc libpq5 && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
RUN pip install --no-cache-dir -e .

COPY configs ./configs
COPY src ./src
COPY scripts ./scripts

ENV PYTHONPATH=/app/src
