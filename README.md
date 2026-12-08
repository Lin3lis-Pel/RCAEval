# AegisRCA — Agentic RAG & Streaming AIOps Platform

Enterprise-style autonomous incident investigation and Root Cause Analysis (RCA) system built on [`phamquiluan/RCAEval`](https://huggingface.co/datasets/phamquiluan/RCAEval) (multi-modal microservice metrics, logs, and distributed traces across RE2 and RE3).

## Architecture Highlights
* **Unified PostgreSQL 16 Storage (`pgvector` + `tsvector`):** Single database holding rolling telemetry windows, normal service baselines, incident state, hybrid RAG embeddings, and full-text search (maps 1:1 to GCP Cloud SQL).
* **Zero-Leakage 80/20 Split:** 80% historical incidents build service baselines, Drain3 log templates, and postmortem memory; 20% held-out incidents are replayed live via **Apache Kafka (KRaft)** and used for benchmark evaluation.
* **CNCF Standards:** **CloudEvents v1.0** alert envelopes on `incidents.alerts`, **OpenTelemetry** tracing (exporting to Arize Phoenix locally / GCP Cloud Trace in production), and **Prometheus** `/metrics` instrumentation.
* **OpenRouter Multi-Model Gateway:** Tiered routing across cost-effective worker models (`xiaomi/mimo-v2.6-flash`, `deepseek/deepseek-v4.1-flash-1017`), `qwen/qwen3-embedding-8b` embeddings, and `meta/muse-ember` for LLM-as-a-Judge faithfulness grading, with fallback chains, PII redaction, and hard `MAX_COST_USD` caps.
* **MCP Tool Boundary & LangGraph Agent:** Agent investigates live anomalies strictly through typed MCP tools (`metrics`, `traces`, `logs`, `knowledge_base`, `topology`) with citation verification before emitting structured RCA reports.

## Key Engineering Decisions
See `docs/adr/` for full Architecture Decision Records:
1. **Single-Database PostgreSQL (`pgvector` + `tsvector`) ([ADR-0001](docs/adr/0001-unified-postgresql-storage.md)):** Avoided introducing a separate vector database or analytical engine (removed DuckDB in favor of native `pandas`/`pyarrow` Parquet reads). Drain3 collapses millions of noisy log lines into a few thousand unique templates, keeping the vector corpus small enough for sub-5 ms `pgvector` HNSW cosine search combined with `tsvector` GIN full-text search via Reciprocal Rank Fusion (RRF), while mapping 1:1 to GCP Cloud SQL.
2. **Apache Kafka (KRaft) + CloudEvents v1.0 ([ADR-0002](docs/adr/0002-kafka-kraft-and-cloudevents.md)):** Single-container KRaft mode eliminates ZooKeeper overhead locally while preserving standard Kafka semantics for GCP Managed Kafka migration. Alert payloads use the CNCF CloudEvents v1.0 envelope.
3. **Drain3 Log Mining Before Embedding:** Raw microservice logs contain millions of nearly identical lines differing only by dynamic IDs, IPs, timestamps, or durations (e.g., `order 1001 from 10.0.0.12 in 42ms`). Embedding raw logs wastes tokens and drowns vector search in repetitive `INFO` noise. **Drain3** uses a fast fixed-depth parse tree with regex masking (`<TS>`, `<UUID>`, `<IP>`, `<DUR>`, `<NUM>`) to collapse millions of raw lines into compact structural templates (`order <NUM> from <IP> in <DUR>`), track per-template `error_rate`, and prioritize error/warning templates before embedding—keeping the vector corpus small, fast, and high-signal.
4. **Pluggable Embeddings (`qwen/qwen3-embedding-8b` + Matryoshka 384d + L2 Normalization):** Started with Alibaba's 8B Qwen3 embedding model via OpenRouter (~$0.01–$0.02/M tokens) behind an `Embedder` protocol:
   * **Matryoshka Truncation (`384` dims):** Models trained with Matryoshka Representation Learning pack the highest-signal semantic features into the leading dimensions. Truncating to the first `384` dimensions retains strong retrieval quality while keeping PostgreSQL `pgvector` HNSW indexes compact and fast, and allows apples-to-apples Phase 6 comparisons against OpenAI and local 384-dim models in the same `vector(384)` column.
   * **L2 Normalization (`v / ||v||`):** After truncation, vectors are rescaled to unit length (`1.0`) so `pgvector` cosine distance (`<=>`) compares pure semantic direction without distortion from varying vector magnitudes.
   * **Planned Accuracy Experiments (Phase 6):** Benchmarking dense vs. lexical vs. RRF hybrid, second-stage Cross-Encoder reranking, HyDE / alert query rewriting, Matryoshka `384` vs. `1024` dimensions, L2-normalized vs. raw vectors across cosine (`<=>`) and Euclidean/inner-product (`<->`, `<#>`) distances, and Qwen3 vs. OpenAI vs. local embeddings.
5. **Cost-Tiered Multi-Model Routing:** Separate fast worker (`xiaomi/mimo-v2.6-flash`), reasoning (`deepseek/deepseek-v4.1-flash-1017`), and judge (`meta/muse-ember`) tiers keep multi-step agent loops inexpensive while preserving objective ground-truth RCA scoring (`root_cause_service`, `fault`) at zero API cost.
6. **Pre-Injection Baseline Isolation & DB-Level Leakage Provenance:** Service baselines read strictly `time < inject_time` from `manifest.train_cases` only and persist `source_case_ids TEXT[]` so automated integration tests verify zero held-out `test_cases` ever enter `service_baselines` or `historical_postmortems`.
7. **Sandboxed Agent Writes, Citation Gating & HITL Approval ([ADR-0003](docs/adr/0003-sandboxed-agent-writes-and-hitl.md)):** The 5 MCP diagnostic tools stay strictly read-only, while agent-proposed remediations and postmortem drafts write solely to isolated PostgreSQL staging tables (`remediation_proposals`, `kb_staging_drafts`, `agent_action_audit`) gated by programmatic citation verification, typed action allowlists, parameter bounds, cooldowns, and LangGraph `interrupt()` HITL approval.

## Engineering Log: Issues Encountered & Resolutions
Real friction points hit during development and how each was resolved:
* **Sock Shop lacks distributed traces in `RCAEval`:** Auditing `cases.parquet` revealed `re2ss`/`re3ss` have `has_logs=True` but `has_traces=False`. Filtered strictly on `has_logs & has_traces`, establishing the true 3-modality dataset at **239 cases** (`ob` = 120, `tt` = 119).
* **Real `traces.parquet` schema quirks:** Live Parquet inspection caught three traps before locking Postgres DDL: `traces.time` is a short `"HH:MM"` clock string (true Unix timestamps live in `startTimeMillis`/`startTime`), `duration` is in **microseconds** (normalized to `duration_ms`), and `statusCode` is nullable (`None` in Train Ticket, gRPC codes `0/4/12/14` in Online Boutique). Updated `TraceSpanEvent` and `live_traces` accordingly.
* **Suite imbalance starving RE3 in `dev` held-out splits:** Two-axis code review caught that uniform proportional capacity allocation gave all 10 `dev` test slots to larger RE2 strata and `0` to RE3 code-level bugs. Fixed via suite-first proportional allocation (`StratumKey(suite, system, fault)`) with an imbalanced regression test, yielding `7 RE2 / 3 RE3` in `dev` test splits.
* **Apache Kafka 3.9.0 KRaft `0.0.0.0` listener rejection:** Binding `KAFKA_LISTENERS` to `0.0.0.0` failed startup validation (`advertised.listeners cannot use nonroutable meta-address 0.0.0.0`). Resolved by using empty-host bind syntax (`PLAINTEXT://:29092,CONTROLLER://:9093,PLAINTEXT_HOST://:9092`).
* **Windows Hugging Face symlink warnings:** `huggingface_hub` cache symlinking warns/degrades without Windows Developer Mode; resolved by copying atomically via `.part` temp files into `data/raw/`.
* **Postgres connection hangs when Docker Desktop is closed:** Added explicit `connect_timeout=5` on `psycopg` connections so offline Docker environments fail fast instead of hanging test runs.
* **OpenRouter `429 Too Many Requests` during bulk log-template embedding:** Upstream `qwen/qwen3-embedding-8b` routes throttled large batches (`>= 40` inputs) and rapid bursts when embedding 1,400+ benign `INFO` Drain3 templates. Resolved by prioritizing error/warning templates first (`error_rate > 0`, capped at 500 templates), truncating oversized log lines to 512 chars, keeping batches `<= 25` with `0.3s` pacing, and adding exponential backoff retry honoring `Retry-After`.
* **OpenRouter `400 Bad Request` on raw container logs:** Unprintable ASCII control characters inside mined container log templates triggered `400 Bad Request` on `/embeddings`. Resolved by stripping ASCII control characters and guaranteeing non-empty UTF-8 input in `OpenRouterEmbedder` before batching, plus surfacing upstream error bodies on HTTP failures.
* **OpenRouter upstream route inconsistency on `dimensions` hint:** One upstream provider route for `qwen/qwen3-embedding-8b` rejected the optional `"dimensions": 384` parameter with HTTP 400 while sibling routes accepted it. Resolved by retrying cleanly without `"dimensions"` on HTTP 400 and applying local Matryoshka 384d truncation + L2 normalization consistently across all providers.
* **PostgreSQL `websearch_to_tsquery` AND-starvation on long SRE queries:** Multi-symptom telemetry queries (~20 tokens) returned `0%` lexical recall because `websearch_to_tsquery` implicitly ANDs every term. Resolved by converting queries into deduplicated OR-joined `to_tsquery` tokens (`build_lexical_tsquery`), lifting Lexical `Service Hit@5` from `0%` to `100%` and boosting Hybrid RRF `MRR` to `93%`.
* **Reasoning models exhausting `max_tokens` in chain-of-thought:** Both `deepseek/deepseek-v4.1-flash-1017` and `meta/muse-ember` allocate completion tokens to internal reasoning first, returning empty `content` when capped at `160–220` tokens. Resolved by setting `max_tokens=2048` with OpenRouter `reasoning: {"effort": "low"}` in `packages/gateway/client.py`.
* **Pre-fault `INFO` log volume truncating post-fault errors in MCP search:** Filtering `errors_only` in Python after `LIMIT 2000` dropped real post-fault stack traces behind thousands of pre-fault `INFO` heartbeats. Resolved by pushing PostgreSQL POSIX regex filtering (`message ~* %s`) into SQL *before* `LIMIT` and fetching full trace time windows before service filtering so `parent_span_id -> span_id` failing-leaf chains remain intact.
* **Disallowed remediation action coercion & ungrounded KB drafts (Phase 5 review):** Initial action parsing silently coerced unrecognized `action_type` strings to `restart_service`, and ungrounded diagnoses (`citations_verified=False`) still wrote rows to `kb_staging_drafts`. *Impact if left unfixed:* a hallucinated or prompt-injected action could trigger unauthorized restarts and self-inflicted downtime on healthy services, while ungrounded postmortem drafts would poison future RAG retrievals with model hallucinations. *Resolution & verification:* passed raw action names directly to `evaluate_remediation_policy` (`action_allowlist` check → `ProposalStatus.BLOCKED`), blocked `KBStagingDraft` writes whenever `citations_verified=False` (logged as `kb_draft_blocked`), paired `(trace_id/span_id, service)` during citation verification, and locked both invariants behind adversarial guardrail unit tests and a live PostgreSQL Main-DB Immutability integration test.
* **Verbose runbook payloads starving LangGraph reasoning JSON output:** Passing uncompacted Markdown runbooks inside MCP tool observations pushed the reasoning prompt near 14 KB and caused `deepseek/deepseek-v4.1-flash-1017` to exhaust `max_tokens=2048` before completing JSON. Resolved by compacting KB hit snippets to 360 chars, raising reasoning `max_tokens=4096` with `response_format={"type": "json_object"}`, and enforcing strict HITL state transitions (`VALID_PROPOSAL_TRANSITIONS` returning `409 Conflict` on invalid transitions) — lifting live 3-case smoke accuracy to 3/3 service & fault localization at `$0.00371` total spend.

## Phase 2 Baseline Benchmark (Pre-Agentic Hybrid RAG)
Before introducing Kafka live replay (Phase 3) and the LangGraph Agentic RAG + MCP loop (Phases 4–5), we benchmarked standard **Hybrid RAG** strictly read-only on the **10 held-out unseen `dev` incidents** (7 RE2 + 3 RE3, zero leakage; total OpenRouter spend: **`$0.0237`**):

![Phase 2 Baseline Benchmark](docs/assets/baseline_rag_benchmark.png)

### Retrieval Mode Comparison (`pgvector` HNSW + `tsvector` GIN)
| Retrieval Mode | Service Hit@5 | Fault Hit@5 | Service MRR |
| :--- | :---: | :---: | :---: |
| **Dense (`qwen/qwen3-embedding-8b`, 384d)** | 90% | 100% | 85% |
| **Lexical (`tsvector` OR `to_tsquery`)** | 100% | 100% | 73% |
| **Hybrid (Reciprocal Rank Fusion)** | **100%** | 90% | **93%** |

### Standard Hybrid RAG Baseline (`deepseek/deepseek-v4.1-flash-1017`, Judge: `meta/muse-ember`)
| Variant | Top-1 Service | Top-3 Service | Fault Acc | Service MRR | Judge Relevance | Judge Faithfulness | Avg Latency | Cost (10 cases) |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **0-Shot Hybrid RAG** | 70% | 70% | 30% | 0.70 | 3.9 / 5 | **3.7 / 5** | 8.0s | $0.011 |
| **2-Shot Hybrid RAG** | **80%** | **80%** | 30% | **0.80** | **4.0 / 5** | 3.5 / 5 | 7.3s | $0.013 |

> **Key Takeaway:** Hybrid RRF retrieval hits **100% Service Hit@5 / 93% MRR**, and 2-shot standard RAG already reaches **80% Top-1 root-cause service localization**—but stalls at **30% Fault Classification Accuracy** because single-shot RAG cannot walk distributed trace spans (`parentSpanID -> spanID`), inspect full per-service metric series, or drill into raw stack traces. This establishes our quantitative baseline for Phase 5 **Agentic RAG + MCP Tools**.

## Quickstart (Local)

### 1. Prerequisites
* Python 3.11+ & [`uv`](https://docs.astral.sh/uv/)
* Docker Desktop (with Docker Compose v2)

### 2. Environment & Dependencies
```powershell
Copy-Item .env.example .env
# Set OPENROUTER_API_KEY in .env
uv sync --dev
```
To include JupyterLab & Matplotlib for local EDA:
```powershell
uv sync --dev --group eda
```

### 3. Start Local Infrastructure
Core stack (**PostgreSQL 16 + `pgvector`** and **Apache Kafka KRaft**):
```powershell
docker compose up -d --wait
```
Include optional CNCF observability stack (**Arize Phoenix** + **Prometheus**):
```powershell
docker compose --profile observability up -d
```

### 4. Sync Data, Migrate & Index (80% Split)
```powershell
uv run python -m services.pipeline.cli sync --profile dev
uv run python -m services.pipeline.cli migrate
uv run python -m services.pipeline.cli index
uv run python -m services.pipeline.cli search "cartservice cpu saturation" --system ob --mode hybrid
```

### 5. Run Local Quality & Test Gates
```powershell
.\scripts\dev.ps1 check
.\scripts\dev.ps1 integration
```

## Repository Structure
```text
├── .github/workflows/   # GitHub Actions CI pipelines (unit + live pgvector integration)
├── data/
│   ├── manifests/       # Deterministic 80/20 split_manifest.json
│   └── runbooks/        # Curated SRE runbooks and OB/TT service topology docs
├── docs/adr/            # Architecture Decision Records
├── infra/               # Postgres init SQL, migrations, Prometheus config, future GCP IaC
├── notebooks/           # Local EDA notebooks
├── packages/
│   ├── common/          # Pydantic domain schemas, 12-factor settings, structured logging
│   ├── gateway/         # OpenRouter multi-model router, guardrails, cost tracker
│   └── rag/             # Drain3 log miner, pluggable embedder, Postgres hybrid retriever
├── services/
│   ├── pipeline/        # RCAEval Parquet loader, 80/20 splitter, baselines, migrations, indexer
│   ├── streaming/       # Kafka replay producer & streaming anomaly detector
│   ├── mcp_server/      # Typed MCP tool server over telemetry and KB
│   └── api/             # FastAPI SSE backend & LangGraph agent orchestrator
├── evals/               # Reproducible RAG/Agent/Model benchmark harness
└── tests/               # Unit and live PostgreSQL integration test suites
```
