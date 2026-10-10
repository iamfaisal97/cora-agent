# CORA backend image (FastAPI + LangGraph). Built by deploy/docker-compose.yml
# with the repository root as context; see deploy/README.md.
FROM ghcr.io/astral-sh/uv:python3.12-bookworm-slim

WORKDIR /srv/cora
ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy \
    PYTHONUNBUFFERED=1

# Dependencies first so code changes don't reinstall them.
COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY app ./app
COPY main.py ./
# /srv/cora/audit holds the audit chain anchors and archives (a volume in
# docker-compose.yml); created here so the volume inherits the owner.
RUN uv sync --frozen --no-dev \
 && useradd --system --uid 10001 --home /srv/cora cora \
 && mkdir -p /srv/cora/audit/anchors /srv/cora/audit/archive \
 && chown -R cora /srv/cora
USER cora

EXPOSE 8000
# Caddy terminates HTTPS in front of this container on the private network.
CMD ["uv", "run", "--no-sync", "uvicorn", "main:app", "--host", "0.0.0.0", "--port", "8000", "--proxy-headers", "--forwarded-allow-ips", "*"]
