# Gemweb2api (gemini-web2api extended) -- stdlib-only Python server.
# No pip install step: the server uses only the Python standard library.
#
# Windows (Docker Desktop) and Linux alike:
#   docker compose up -d --build
#   docker compose logs -f        (the admin key is printed at startup)
# Then open http://localhost:8081/dashboard
FROM python:3.12-slim

ENV PYTHONUNBUFFERED=1 \
    PYTHONDONTWRITEBYTECODE=1 \
    PYTHONUTF8=1 \
    GEMINI_WEB2API_HOST=0.0.0.0

WORKDIR /app

# Non-root. UID 1000 is the usual first user on Linux, so a bind-mounted
# ./data stays writable there; Docker Desktop on Windows does not care.
RUN groupadd --gid 1000 gemweb2api \
    && useradd --uid 1000 --gid 1000 --no-create-home \
        --shell /usr/sbin/nologin gemweb2api \
    && mkdir -p /app/data \
    && chown -R gemweb2api:gemweb2api /app

# Copy the project (server, cookie capture, config example, launchers,
# docs, browser extension, skills, tools). .dockerignore keeps config.json,
# data/, cookie/key files, .env*, .git, caches, logs and release zips out,
# so no secret from the build folder can be baked into the image.
COPY --chown=gemweb2api:gemweb2api . .

USER gemweb2api

# The server listens on port 8081 by default (override with
# GEMINI_WEB2API_PORT -- and map that same port).
EXPOSE 8081

# Accounts, API keys and request logs live under data/; mount it to
# persist them across container restarts (docker-compose.yml does).
VOLUME /app/data

# /health needs no auth and no Gemini account. Stdlib urllib, because
# the slim image has no curl/wget. Honours GEMINI_WEB2API_PORT.
HEALTHCHECK --interval=30s --timeout=5s --start-period=10s --retries=3 \
    CMD python3 -c "import os,urllib.request,sys; p=os.environ.get('GEMINI_WEB2API_PORT') or '8081'; sys.exit(0 if urllib.request.urlopen('http://127.0.0.1:'+p+'/health', timeout=4).status == 200 else 1)"

# Works with no config.json present -- the server falls back to defaults
# and generates an admin key into data/ on first run (see the logs).
# Configure through GEMINI_WEB2API_* environment variables, or mount a
# config.json read-only and add --config (see docker-compose.yml).
CMD ["python3", "gemini_web2api_extended.py"]
