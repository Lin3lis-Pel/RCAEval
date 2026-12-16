FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS builder
WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY packages ./packages
COPY services ./services
COPY data/runbooks ./data/runbooks
COPY data/manifests ./data/manifests
COPY docs/benchmarks ./docs/benchmarks
RUN uv sync --frozen --no-dev

FROM python:3.11-slim-bookworm AS runtime
WORKDIR /app

RUN groupadd --gid 10001 aegis && useradd --uid 10001 --gid aegis --create-home aegis

COPY --from=builder --chown=aegis:aegis /app/.venv /app/.venv
COPY --from=builder --chown=aegis:aegis /app/packages /app/packages
COPY --from=builder --chown=aegis:aegis /app/services /app/services
COPY --from=builder --chown=aegis:aegis /app/data /app/data
COPY --from=builder --chown=aegis:aegis /app/docs/benchmarks /app/docs/benchmarks

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER aegis
EXPOSE 8000

HEALTHCHECK --interval=15s --timeout=5s --start-period=15s --retries=3 \
  CMD python -c "import urllib.request; urllib.request.urlopen('http://127.0.0.1:8000/health', timeout=3)" || exit 1

CMD ["uvicorn", "services.api.server:app", "--host", "0.0.0.0", "--port", "8000"]
