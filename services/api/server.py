"""ASGI entrypoint for running AegisRCA API under Uvicorn/Gunicorn in Docker and Kubernetes."""

from __future__ import annotations

from services.api.app import build_default_app

app = build_default_app()
