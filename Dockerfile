FROM python:3.13-slim

WORKDIR /app

ENV PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUNBUFFERED=1 \
    PIP_NO_CACHE_DIR=1

# libatomic1 is needed by Playwright's bundled Node driver to even run
# `playwright install --with-deps`, which otherwise has nothing to bootstrap from.
RUN apt-get update \
    && apt-get install -y --no-install-recommends libatomic1 \
    && rm -rf /var/lib/apt/lists/*

COPY requirements.txt .
RUN pip install -r requirements.txt \
    && playwright install --with-deps chromium

COPY . .

EXPOSE 8787

# Render injects $PORT at runtime; default to 8787 for local `docker run`.
CMD gunicorn web_server:app \
    --bind 0.0.0.0:${PORT:-8787} \
    --workers 2 \
    --timeout 120
