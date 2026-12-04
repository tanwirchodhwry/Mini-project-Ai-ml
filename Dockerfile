# syntax=docker/dockerfile:1

# ---------------------------------------------------------------------------
# Stage 1 - builder
# Installs the Python dependencies into an isolated virtualenv. Nothing from
# this stage ships except /opt/venv, so pip caches and build leftovers are
# discarded with the stage.
# ---------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS builder

ENV PIP_NO_CACHE_DIR=1 \
    PIP_DISABLE_PIP_VERSION_CHECK=1 \
    PYTHONDONTWRITEBYTECODE=1

WORKDIR /build

RUN python -m venv /opt/venv
ENV PATH="/opt/venv/bin:$PATH"

# requirements.txt changes far less often than application code, so this
# layer stays cached across normal rebuilds.
COPY requirements.txt ./
RUN pip install --no-cache-dir -r requirements.txt

# ---------------------------------------------------------------------------
# Stage 2 - runtime
# Only the virtualenv and the files the app actually needs at runtime.
# ---------------------------------------------------------------------------
FROM python:3.12-slim-bookworm AS runtime

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PATH="/opt/venv/bin:$PATH" \
    PORT=10000

# The only system libraries the wheels need. --no-install-recommends and the
# apt list cleanup keep this layer small.
RUN apt-get update \
 && apt-get install -y --no-install-recommends \
        libgomp1 \
        libglib2.0-0 \
 && rm -rf /var/lib/apt/lists/*

# Run as an unprivileged user.
RUN groupadd --system --gid 10001 skyguard \
 && useradd --system --uid 10001 --gid skyguard --create-home skyguard

WORKDIR /app

# Dependencies from the builder stage.
COPY --from=builder /opt/venv /opt/venv

# Application code only - no README, scripts, tests or local data.
COPY app.py auth.py alerts.py database.py detector.py ml_model.py ./
COPY templates ./templates
COPY static ./static

# Writable locations: SQLite DB, trained model, alert log, uploads, results.
RUN mkdir -p instance static/uploads static/results \
 && chown -R skyguard:skyguard /app

USER skyguard

EXPOSE 10000

HEALTHCHECK --interval=30s --timeout=5s --start-period=20s --retries=3 \
  CMD python -c "import os, urllib.request; urllib.request.urlopen('http://127.0.0.1:' + os.environ.get('PORT', '10000') + '/health', timeout=3)"

# One worker is required: the live feed keeps its frame buffer in memory.
# Threads keep the MJPEG stream and normal requests responsive.
# Render sets PORT (10000 by default); local Compose uses the same default.
CMD ["sh", "-c", "exec gunicorn app:app --bind 0.0.0.0:${PORT:-10000} --workers 1 --threads 8 --timeout 120 --access-logfile - --error-logfile -"]
