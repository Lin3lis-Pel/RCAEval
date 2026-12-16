FROM ghcr.io/astral-sh/uv:python3.11-bookworm-slim AS builder
WORKDIR /app

ENV UV_COMPILE_BYTECODE=1 \
    UV_LINK_MODE=copy

COPY pyproject.toml uv.lock README.md ./
RUN uv sync --frozen --no-dev --no-install-project

COPY packages ./packages
COPY services ./services
RUN uv sync --frozen --no-dev

FROM python:3.11-slim-bookworm AS runtime
WORKDIR /app

RUN groupadd --gid 10001 aegis && useradd --uid 10001 --gid aegis --create-home aegis

COPY --from=builder --chown=aegis:aegis /app/.venv /app/.venv
COPY --from=builder --chown=aegis:aegis /app/packages /app/packages
COPY --from=builder --chown=aegis:aegis /app/services /app/services

ENV PATH="/app/.venv/bin:$PATH" \
    PYTHONUNBUFFERED=1

USER aegis
EXPOSE 9101

CMD ["python", "-m", "services.streaming.cli", "consume", "--group-id", "aegis-anomaly-detector", "--metrics-port", "9101"]
