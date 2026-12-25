# Multi-stage production image for SIFT Gate-1 invited beta.
# Installs runtime dependencies only from pyproject.toml (no dev tools, no pip cache).

FROM python:3.12-slim AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1

WORKDIR /build
COPY pyproject.toml ./

RUN python -c "import subprocess, sys, tomllib; \
deps = tomllib.load(open('pyproject.toml', 'rb'))['project']['dependencies']; \
subprocess.check_call([sys.executable, '-m', 'pip', 'install', '--no-cache-dir', '--prefix=/install', *deps])"

FROM python:3.12-slim AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PYTHONPATH=/app \
    SIFT_ENV=production \
    SIFT_DATA_DIR=/app/data \
    SIFT_WAREHOUSE_DIR=/app/warehouse

RUN apt-get update \
    && apt-get install -y --no-install-recommends fonts-dejavu-core \
    && rm -rf /var/lib/apt/lists/* \
    && groupadd --gid 10001 --system sift \
    && useradd --uid 10001 --gid 10001 --system --create-home --home-dir /home/sift --shell /usr/sbin/nologin sift

COPY --from=builder /install /usr/local

WORKDIR /app

# Copy application code, Python data modules ONLY (never warehouse parquet),
# operator scripts, static web assets, and package metadata.
COPY pyproject.toml ./
COPY sift/ ./sift/
COPY data/*.py ./data/
COPY scripts/ ./scripts/
COPY web/ ./web/

RUN mkdir -p /app/data /app/warehouse /app/backups \
    && chown -R sift:sift /app/data /app/warehouse /app/backups

USER sift

EXPOSE 8080

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
    CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8080/api/health', timeout=3).read()"

CMD ["uvicorn", "sift.web.app:create_app", "--factory", "--host", "0.0.0.0", "--port", "8080", "--workers", "1", "--no-proxy-headers"]
