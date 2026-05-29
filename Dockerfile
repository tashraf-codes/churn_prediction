FROM python:3.11.14-slim

WORKDIR /app

RUN apt-get update && apt-get install -y --no-install-recommends \
    postgresql-client \
    libpq-dev \
    gcc \
    && rm -rf /var/lib/apt/lists/*

COPY pyproject.toml ./
COPY src/ src/

RUN pip install --no-cache-dir -e . \
    && pip install --no-cache-dir psycopg2-binary

COPY configs/ configs/
COPY frontend/ frontend/
COPY alembic.ini ./

RUN mkdir -p artifacts

COPY docker-entrypoint.sh /entrypoint.sh
RUN chmod +x /entrypoint.sh

EXPOSE 8000
ENTRYPOINT ["/entrypoint.sh"]
