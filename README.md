# AegisRCA — Agentic RAG & Streaming AIOps Platform

Enterprise-style autonomous incident investigation and Root Cause Analysis (RCA) system built on [`phamquiluan/RCAEval`](https://huggingface.co/datasets/phamquiluan/RCAEval) (multi-modal microservice metrics, logs, and distributed traces across RE2 and RE3).

## Architecture Highlights
* **Unified PostgreSQL 16 Storage (`pgvector` + `tsvector`):** Single database holding rolling telemetry windows, normal service baselines, incident state, hybrid RAG embeddings, and full-text search (maps 1:1 to GCP Cloud SQL).
* **Zero-Leakage 80/20 Split:** 80% historical incidents build service baselines, Drain3 log templates, and postmortem memory; 20% held-out incidents are replayed live via **Apache Kafka (KRaft)** and used for benchmark evaluation.
* **CNCF Standards:** **CloudEvents v1.0** alert envelopes on `incidents.alerts`, **OpenTelemetry** tracing (exporting to Arize Phoenix locally / GCP Cloud Trace in production), and **Prometheus** `/metrics` instrumentation.
* **OpenRouter Multi-Model Gateway:** Tiered routing across cost-effective worker models (e.g., DeepSeek, Qwen) and frontier models reserved for LLM-as-a-Judge faithfulness grading, with fallback chains, PII redaction, and hard `MAX_COST_USD` caps.
* **MCP Tool Boundary & LangGraph Agent:** Agent investigates live anomalies strictly through typed MCP tools (`metrics`, `traces`, `logs`, `knowledge_base`, `topology`) with citation verification before emitting structured RCA reports.

## Quickstart (Local)

### 1. Prerequisites
* Python 3.11+ & [`uv`](https://docs.astral.sh/uv/)
* Docker Desktop (with Docker Compose v2)

### 2. Environment & Dependencies
```powershell
Copy-Item .env.example .env
uv sync --dev
```
To include JupyterLab & Matplotlib for local EDA:
```powershell
uv sync --dev --group eda
```

### 3. Start Local Infrastructure
Core stack (**PostgreSQL 16 + `pgvector`** and **Apache Kafka KRaft**):
```powershell
docker compose up -d
```
Include optional CNCF observability stack (**Arize Phoenix** + **Prometheus**):
```powershell
docker compose --profile observability up -d
```

### 4. Run Local Quality & Test Gates
```powershell
.\scripts\dev.ps1 check
```

## Repository Structure
```text
├── .github/workflows/   # GitHub Actions CI pipelines
├── docs/adr/            # Architecture Decision Records
├── infra/               # Postgres init SQL, Prometheus config, future GCP IaC
├── notebooks/           # Local EDA notebooks
├── packages/
│   ├── common/          # Pydantic domain schemas, 12-factor settings, structured logging
│   ├── gateway/         # OpenRouter multi-model router, guardrails, cost tracker
│   └── rag/             # Drain3 log miner, Postgres hybrid retriever & reranker
├── services/
│   ├── pipeline/        # RCAEval Parquet loader, stratified 80/20 splitter, Postgres migrations & indexer
│   ├── streaming/       # Kafka replay producer & streaming anomaly detector
│   ├── mcp_server/      # Typed MCP tool server over telemetry and KB
│   └── api/             # FastAPI SSE backend & LangGraph agent orchestrator
├── evals/               # Reproducible RAG/Agent/Model benchmark harness
└── tests/               # Unit and integration test suites
```
