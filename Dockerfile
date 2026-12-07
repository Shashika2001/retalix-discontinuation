# Retalix discontinuation model - online API + batch scoring image.
# Build:  docker build -t retalix-discontinuation .
# Run:    docker compose up            (mounts ProductDetails.csv read-only, see docker-compose.yml)

FROM python:3.14-slim

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    RETALIX_DATA_DIR=/data \
    SERVE_PORT=8000

WORKDIR /app

# Dependencies first, so code changes do not reinstall them
COPY requirements-serve.txt .
RUN pip install -r requirements-serve.txt

# Application code, settings and versioned model artefacts (no data, no secrets)
COPY src/ src/
COPY serve/ serve/
COPY models/ models/
COPY config.yaml batch_predict.py monitor.py rollback.py ./

# Unprivileged user; it owns only the log directory it writes to
RUN useradd --create-home --uid 10001 --shell /usr/sbin/nologin app \
    && mkdir -p /app/monitoring/serve \
    && chown -R app:app /app/monitoring
USER app

EXPOSE 8000
HEALTHCHECK --interval=30s --timeout=5s --start-period=30s --retries=3 \
    CMD python -c "import urllib.request,sys; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=4).status == 200 else 1)"

CMD ["sh", "-c", "exec uvicorn serve.app:app --host 0.0.0.0 --port ${SERVE_PORT}"]
