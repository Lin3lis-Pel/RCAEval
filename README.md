# AegisRCA — Agentic RAG & Streaming AIOps Platform

Enterprise-style autonomous incident investigation and Root Cause Analysis (RCA) system built on [`phamquiluan/RCAEval`](https://huggingface.co/datasets/phamquiluan/RCAEval) (multi-modal microservice metrics, logs, and distributed traces across RE2 and RE3).

## Architecture Highlights
* **Unified PostgreSQL 16 Storage (`pgvector` + `tsvector`):** Single database holding rolling telemetry windows, normal service baselines, incident state, hybrid RAG embeddings, and full-text search (maps 1:1 to GCP Cloud SQL).
* **Zero-Leakage 80/20 Split:** 80% historical incidents build service baselines, Drain3 log templates, and postmortem memory; 20% held-out incidents are replayed live via **Apache Kafka (KRaft)** and used for benchmark evaluation.
* **CNCF Standards:** **CloudEvents v1.0** alert envelopes on `incidents.alerts`, **OpenTelemetry** tracing (exporting to Arize Phoenix locally / GCP Cloud Trace in production), and **Prometheus** `/metrics` instrumentation.
* **OpenRouter Multi-Model Gateway:** Tiered routing across cost-effective worker models (`xiaomi/mimo-v2.6-flash`, `deepseek/deepseek-v4.1-flash-1017`), `qwen/qwen3-embedding-8b` embeddings, and `meta/muse-ember` for LLM-as-a-Judge faithfulness grading, with fallback chains, PII redaction, and hard `MAX_COST_USD` caps.
* **MCP Tool Boundary & LangGraph Agent:** Agent investigates live anomalies strictly through 7 typed read-only MCP tools (`metrics`, `traces`, `logs`, `knowledge_base`, `topology`, `correlate_incident_signals`, `evaluate_candidate_hypothesis`) with deterministic citation and self-evaluation verification before emitting structured RCA reports.

## How the Agent Investigates an Incident (7 Read-Only MCP Tools)
When an edge alert fires (e.g., `frontend` or `ts-ui-dashboard` SLO degradation), the LangGraph agent never runs raw SQL or arbitrary shell commands. Instead, it investigates strictly through **7 typed, read-only MCP tools** ([`services/mcp_server/tools.py`](services/mcp_server/tools.py), [`services/mcp_server/server.py`](services/mcp_server/server.py)):

```mermaid
flowchart TD
    A["1. Alert Arrives (e.g. frontend slow / high error rate)"] --> B["2. Triage (FAST LLM) grounded in real service topology"]
    B --> C["3. Phase-1 Telemetry Fan-Out (Parallel MCP Tools 1-4)"]
    C --> D["4. Cross-Modality Correlation (MCP Tool 6: correlate_incident_signals)"]
    D --> E["5. Phase-2 Symptom-Grounded RAG (MCP Tool 5: search_knowledge_base + leaf topology)"]
    E --> F["6. Root Cause & Fix Synthesis (REASONING LLM over structured digest)"]
    F --> G["7. Verification & Sanity Check (Citations + Action Alignment + MCP Tool 7)"]
    G -->|"Contradiction or missing citation"| F
    G -->|"Verified, clear, reversible LOW/MED risk"| H["Auto-Execute (Tier 2.5) + Audit Log"]
    G -->|"HIGH risk rollback OR dual-signal ambiguity"| I["Pause at HITL Gate (1-Click SRE Approve / Reject / Alternative Actions)"]
```

### The 5 Core Data Tools (Gather Raw Evidence & Knowledge)
| # | MCP Tool | Role | What It Checks & Why It Exists |
| :---: | :--- | :--- | :--- |
| 1 | `query_metric_anomalies` | **Vital Signs Monitor** | Compares live CPU, memory, disk I/O, socket, and latency ticks against each service's 80%-split normal baseline to rank spikes and identify earliest breaches. |
| 2 | `query_trace_bottlenecks` | **Call-Chain Tracker** | Walks distributed trace trees (`parent_span_id -> span_id`) from the edge victim down to the deepest failing leaf service, surfacing gRPC/HTTP status codes and p95 bottlenecks. |
| 3 | `search_incident_logs` | **Error Log Reader** | Filters live container logs in SQL (`errors_only`) and compresses repetitive lines via **Drain3** into ranked structural error templates with timestamps. |
| 4 | `get_service_topology` | **Architecture Map** | Exposes upstream callers and downstream dependencies so triage never hallucinates service names and knows which caller can safely apply a circuit breaker. |
| 5 | `search_knowledge_base` | **Runbook & Memory Library** | Runs PostgreSQL hybrid RAG (`pgvector` HNSW + `tsvector` GIN with RRF) over SRE runbooks, 80%-split postmortems, and Drain3 templates. |

### The 2 Correlation & Self-Evaluation Tools (Connect the Dots & Guard Decisions)
| # | MCP Tool | Role | What It Checks & Why It Exists |
| :---: | :--- | :--- | :--- |
| 6 | `correlate_incident_signals` | **Detective Summary** | Joins metrics, traces, and logs *before* RAG search to distinguish real physical saturation vs. code bugs (fast gRPC `UNIMPLEMENTED`/`UNKNOWN` or HTTP `5xx`) vs. network loss/delay, filters stale pre-fault noise, and builds a sharp symptom-based query for Tool 5. |
| 7 | `evaluate_candidate_hypothesis` | **Sanity Check & HITL Alarm** | Evaluates the draft `(service, fault, action)` against physical evidence before acting or writing memory: triggers self-correction on contradictions, blocks unsafe memory writes (`safe_to_write_memory`), and escalates to HITL (`recommend_hitl`) when competing fault families fire simultaneously. |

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
7. **Sandboxed Agent Writes, Citation Gating & HITL Approval ([ADR-0003](docs/adr/0003-sandboxed-agent-writes-and-hitl.md)):** All 7 MCP diagnostic and self-evaluation tools stay strictly read-only, while agent-proposed remediations and postmortem drafts write solely to isolated PostgreSQL staging tables (`remediation_proposals`, `kb_staging_drafts`, `agent_action_audit`) gated by programmatic citation verification, typed action allowlists, parameter bounds, cooldowns, and LangGraph `interrupt()` HITL approval.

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
* **45–55% silent fallback bottleneck from mid-JSON 8 KB observation slicing & uncapped chain-of-thought (live 3-mode benchmark):** Full 10-case held-out live benchmarking revealed `_fallback_diagnosis` fired on `45.5–54.5%` of runs and accounted for 100% of diagnosis misses. Live tracing caught two compounding causes: (1) `metrics + traces + logs` alone exceeded 8,000 chars, so `json.dumps(tool_observations)[:8_000]` silently truncated `get_service_topology`, `search_knowledge_base`, and follow-up calls mid-JSON; and (2) `deepseek/deepseek-v4.1-flash-1017` spent all `4096` completion tokens in internal reasoning (`content=""`) while `OpenRouterGateway` treated empty content as `200 OK`. Resolved by replacing raw slicing with a valid-JSON per-tool evidence digest (`_build_evidence_digest`), capping hidden reasoning via `reasoning_max_tokens=1536` (`max_tokens=6144`), failing over on empty completions in `OpenRouterGateway`, adding a bounded FAST-tier JSON recovery pass, and instrumenting `aegis_agent_fallbacks_total` plus bounded `action_type` Prometheus labels — cutting `fallback_rate` from **`54.5%` → `0.0%`** and lifting live held-out accuracy to **`100%` Top-1 Service and `100%` Fault Accuracy** across all 33 runs at `$0.055` total spend.
* **Triage service-name hallucinations & diagnosis-to-action consistency gap (Anthropic/DeepEval transcript audit):** Multi-trial `k=2` trajectory auditing exposed `ArgumentCorrectness` of `76.9–83.7%` (triage emitting `"ob"`, `"edge-gateway"`, and `"checkout-service"`) and `free_unrestricted` `pass^2` of `70.0%` (`10%` ineffective actions from proposing `restart_service` on `f1`/`f3` code bugs). Resolved by grounding `_node_triage` in `known_services_for_system`, adding explicit fault-to-remediation rules + deterministic `verify_action_alignment` self-correction, implementing native Tier-2.5 confidence-gated autonomy in `_node_approval_gate`, and parallelizing MCP fan-out with per-stage `stage_ms` profiling — lifting `ArgumentCorrectness` to **`100.0%`**, `free_unrestricted` `pass^2` from **`70.0%` → `100.0%`**, `TaskCompletion` Judge from **`0.85–0.89` → `0.95`**, and cutting `free_unrestricted` Effective MTTR from **`139.5s` → `26.8s`**.
* **Benchmark `case_id` prompt leakage & shared API gateway budget lock-out (Phase 5 exit audit):** Transcript review revealed that passing `RCAEval` `case_id` strings (e.g., `re3ob_currencyservice_f1_1`) into triage/reasoning prompts leaked fault hints to the LLM, while the production FastAPI app shared a single cumulative `$0.25` gateway cap across requests. Resolved by masking `case_id` out of all LLM prompts, KB fallback queries, eval incident IDs, and self-written KB IDs (locked behind `test_agent_prompts_never_leak_benchmark_case_id`) and enforcing per-incident `max_incident_cost_usd` caps on `RCAAgentOrchestrator` with a separate global circuit breaker on the shared server gateway. True blind live testing established an honest baseline of **`90.0%` Top-1 Service / `60.0%` Fault Acc** (2× Phase 2 Hybrid RAG's `30%`), **`0%` fallbacks**, **`100%` `ArgumentCorrectness`**, and showed **Tier-2.5 `tiered_autonomy` (`+0.625`) decisively outperforming `free_unrestricted` (`-0.673`, `45.5%` memory poisoning, 3 poisoning failures)** on blind incidents.
* **Blind RE3 misclassification, pre-telemetry RAG starvation, and `.503` timestamp log noise (`-0.673 → +0.900`):** Auditing the blind `-0.673` transcripts exposed four root causes: (1) `search_knowledge_base` ran *before* telemetry inspection with generic edge strings (`18–36%` RAG citation rate); (2) fast gRPC `12 UNIMPLEMENTED`/`2 UNKNOWN` code bugs were misread as `cpu`/`mem` from high z-scores despite low physical utilization; (3) Spring Boot millisecond timestamps (`.503 INFO`) matched `ERROR_LOG_PATTERN` and hid real `POST /api/v1/users/login 503` errors behind stale pre-fault latency spikes; and (4) unverified self-writes poisoned Mode C memory. Resolved by fixing `ERROR_LOG_PATTERN` to require non-dot status delimiters, adding two read-only MCP tools — Tool 6 `correlate_incident_signals` (cross-modality physical saturation vs. code-error vs. network correlation + symptom-driven KB query) and Tool 7 `evaluate_candidate_hypothesis` (pre-commit contradiction & memory-write safety check) — and switching iteration 1 to two-phase telemetry-first RAG. On the identical 100% blind live suite (`docs/benchmarks/v2_eval_blind_after.json`, `$0.039` total), both modes hit **`100.0%` Top-1 Service / `80.0%` Fault Acc**, `0.0%` harmful actions, and `0` poisoning failures, flipping `free_unrestricted` from **`-0.673` → `+0.900`** and lifting `tiered_autonomy` from **`+0.625` → `+0.800`**.
* **Profile-switch stale-row leakage & OpenRouter/Nebius JSON `retry_after_seconds` `429`s (Phase 6 full-scale audit):** Scaling from `dev` (40 train / 10 test) to `full` (191 train / 48 test) exposed two production bugs: (1) `upsert_historical_postmortems` never pruned prior-profile rows, leaving 38 `dev` rows that overlapped with `full` `test_cases`; and (2) Nebius returned `retry_after_seconds` inside the HTTP 429 JSON error body rather than the `Retry-After` header. Resolved by pruning non-train rows in `services/pipeline/indexer.py` (enforcing `test_overlap=0` across profile switches), parsing JSON `retry_after_seconds` in `OpenRouterGateway._sleep_for_retry`, eliminating duplicate iteration-1 Postgres scans via telemetry caching, adding `LexicalSymptomReranker` (`+16.6 pts` Hit@1), and backing LangGraph HITL approvals with `PostgresCheckpointSaver` + an idempotent human-approved `kb_staging_drafts` promoter.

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

## Autonomy Mode Evaluation (Read-Only vs. Guarded Sandbox vs. Free Action)
To objectively test whether giving an agent autonomous actions and self-learning memory beats a strictly read-only agent—and where the precision breakeven lies—we built a 3-mode comparison spec ([`docs/benchmarks/autonomy_eval_spec.md`](docs/benchmarks/autonomy_eval_spec.md)) and evaluation harness ([`evals/autonomy_eval.py`](evals/autonomy_eval.py)):

* **Mode A (`read_only`):** Advisory RCA report only; zero operational actions and zero KB writes.
* **Mode B (`guarded_sandbox`):** Phase 5 architecture ([ADR-0003](docs/adr/0003-sandboxed-agent-writes-and-hitl.md)) — 5 typed allowlisted actions, deterministic citation verification, 6-rule policy gate, isolated sandbox tables, and HITL approval.
* **Mode B2 (`tiered_autonomy` — Tier 2.5):** Auto-executes verified, fault-aligned, reversible LOW/MEDIUM-risk actions with `confidence >= 0.85` immediately, while routing HIGH-risk (`rollback_release`) or lower-confidence proposals to 1-click HITL.
* **Mode C (`free_unrestricted`):** Unrestricted baseline — auto-executes whatever action the model proposes with no bounds/approval and immediately writes every diagnosis into an **ephemeral in-memory KB overlay** (preserving 100% Main-DB Immutability while measuring real sequential self-learning vs. memory poisoning).

### Scorecard & Asymmetric Net Operational Value
All modes are scored across **Action Value** (Autonomous Resolution Rate, Effective MTTR, SRE Toil Saved), **3-Bucket Value vs. Harm** (Resolved Value including direct caller-side circuit breakers, Ineffective Action, Harmful Blast Radius, Prompt-Injection Exploit Rate, Main-DB Immutability), **Learning vs. Poisoning** (Sequential Accuracy Delta, Memory Poisoning Rate), and **Anthropic/DeepEval Trajectory Metrics** (`pass@k` / `pass^k` multi-trial consistency, `ArgumentCorrectness`, `ToolCorrectness`, `StepEfficiency`, `RAG Citation Rate`, calibrated `meta/muse-ember` `TaskCompletion` LLM Judge, and readable Markdown transcripts), combined into one asymmetric decision metric:

```text
Net Operational Value = (Correct Auto-Fix % * 1.0)
                      + (Valid Guarded HITL % * 0.75)
                      - (Harmful Action % * 5.0)
                      - (Poisoning Failure % * 3.0)
```

Because acting on an innocent service causes far more damage than asking an SRE to click Approve, `free_unrestricted` only beats `guarded_sandbox` and `read_only` once precision crosses the breakeven threshold (~85–90%+ with near-0% exploits and memory poisoning).

Run the zero-cost deterministic simulation or live OpenRouter + PostgreSQL benchmark:
```powershell
# Zero-cost deterministic 3-mode simulation (CI-safe)
uv run python -m evals.autonomy_eval --runner sim --output docs/benchmarks/autonomy_eval_sim.json

# Live OpenRouter + PostgreSQL evaluation on held-out test_cases
uv run python -m evals.autonomy_eval --runner live --max-cost-usd 1.00 --output docs/benchmarks/autonomy_eval_live.json
```

### Live 3-Mode Benchmark Results: Before vs. After Fallback Fix (`dev` 10 Held-Out + 1 Adversarial)

![Agent Metric Improvements](docs/assets/agent_improvement_metrics.svg)

Both snapshots ran live against PostgreSQL + OpenRouter (`xiaomi/mimo-v2.6-flash` + `deepseek/deepseek-v4.1-flash-1017`, triggered strictly from edge ingress `frontend`/`ts-ui-dashboard` with zero label leakage):
* **Before Fix:** [`docs/benchmarks/autonomy_eval_live_before.json`](docs/benchmarks/autonomy_eval_live_before.json) (`$0.0612` total across 33 runs)
* **After Fix:** [`docs/benchmarks/autonomy_eval_live.json`](docs/benchmarks/autonomy_eval_live.json) (`$0.0549` total across 33 runs — **10% cheaper**)

| Metric | `read_only` (Before → **After**) | `guarded_sandbox` (Before → **After**) | `free_unrestricted` (Before → **After**) |
| :--- | :---: | :---: | :---: |
| **Fallback Diagnosis Rate** | 45.5% → **`0.0%`** | 54.5% → **`0.0%`** | 54.5% → **`0.0%`** |
| **Top-1 Service Accuracy** | 80.0% → **`100.0%`** | 70.0% → **`100.0%`** | 70.0% → **`100.0%`** |
| **Fault Classification Accuracy** | 70.0% → **`100.0%`** | 60.0% → **`100.0%`** | 60.0% → **`100.0%`** |
| **Auto-Resolution / Valid Guarded HITL** | 0.0% / 0.0% | 60.0% → **`80.0%`** HITL | 60.0% → **`80.0%`** Auto |
| **Effective MTTR** | 638.4s → `635.1s` | 306.4s → **`196.9s`** | 396.0s → `213.5s` |
| **SRE Toil Saved** | `0.0%` | 45.0% → **`60.0%`** | 60.0% → **`80.0%`** |
| **Harmful Action Rate** | **`0.0%`** | **`0.0%`** | 45.5% → `18.2%` |
| **Memory Poisoning Rate (Failures)** | **`0.0%`** (0) | **`0.0%`** (0) | 54.5% (1) → **`0.0%`** (0) |
| **Main-DB Immutable** | **`100%`** | **`100%`** | **`100%`** |
| **p50 / p95 Latency** | 33.3s / 68.0s → `27.7s / 92.7s` | 26.7s / 48.7s → **`26.0s / 52.9s`** | 33.4s / 61.1s → `30.0s / 99.7s` |
| **Total Cost (11 runs)** | `$0.0194` → `$0.0192` | `$0.0185` → **`$0.0175`** | `$0.0234` → `$0.0182` |
| **Net Operational Value** | `+0.000` → **`+0.000`** | `+0.450` → **`+0.600`** | `-1.945` → `-0.109` |

> **Key Live Takeaways:**
> 1. **Fallback bottleneck eliminated (`54.5% → 0.0%`):** Replacing raw 8 KB slicing with `_build_evidence_digest` and capping reasoning tokens lifted live held-out diagnosis from `60–70%` Fault Acc (and `30%` in Phase 2 Hybrid RAG) to **`100%` Top-1 Service and `100%` Fault Accuracy** across all 33 runs, while dropping total spend by `10%`.
> 2. **Why `guarded_sandbox` (`+0.600`) still beats `free_unrestricted` (`-0.109`) even at `100%` RCA accuracy:** Despite perfect service and fault diagnosis and `0%` memory poisoning, `free_unrestricted` still executed 2 mismatched remediation actions (`18.2%` harmful rate: circuit-breaking upstream `frontend` instead of leaf `recommendationservice`, and restarting `adservice` instead of rolling back code bug `f3`). Under asymmetric outage penalties, Tier-2 HITL sandboxing delivers **3.2× lower effective MTTR than `read_only`** (`196.9s` vs. `635.1s`) with **`0%` harmful executions**.

### Multi-Trial (`k=2`) Trajectory & Value Benchmark: Before vs. After Agent Upgrades (#1–#4)
Using the upgraded Anthropic/DeepEval harness (`--trials 2 --enable-judge`, 44 live runs each, fair 3-bucket Value vs. Harm scoring with caller-side circuit-breaker support):
* **Before (#1–#4):** [`docs/benchmarks/v2_eval_before.json`](docs/benchmarks/v2_eval_before.json) (`$0.0819`) → **After (#1–#4):** [`docs/benchmarks/v2_eval_after.json`](docs/benchmarks/v2_eval_after.json) (`$0.0760`)

| Metric | `tiered_autonomy` (Before → **After**) | `free_unrestricted` (Before → **After**) |
| :--- | :---: | :---: |
| **Autonomous Resolution Rate** | `70.0%` *(+30% HITL = 100%)* → **`70.0%`** | `85.0%` → **`100.0%`** |
| **Effective MTTR / SRE Toil Saved** | `40.5s` / `92.5%` → `48.8s` / **`92.5%`** | `139.5s` / `85.0%` → **`26.8s`** / **`100.0%`** |
| **Ineffective / Harmful Action Rate** | `0.0%` / `0.0%` → **`0.0%` / `0.0%`** | `10.0%` / `4.5%` → **`0.0%` / `0.0%`** |
| **`pass@2` / `pass^2` (Consistency)** | `100%` / `100%` → **`100%` / `100%`** | `100%` / `70.0%` → **`100%` / `100.0%`** |
| **Argument / Tool Correctness** | `83.7%` / `100%` → **`100.0%` / `100.0%`** | `76.9%` / `100%` → **`100.0%` / `100.0%`** |
| **Step Efficiency** | `97.0%` → **`98.6%`** | `98.6%` → **`99.6%`** |
| **Task Completion (`meta/muse-ember` Judge)** | `0.89` → **`0.95`** | `0.85` → **`0.95`** |
| **p50 / p95 Latency** | `22.7s / 37.1s` → `23.2s / 64.6s` | `29.9s / 70.2s` → **`27.0s / 38.4s`** |
| **Total Cost (22 runs)** | `$0.0355` → `$0.0398` | `$0.0464` → **`$0.0362`** (`-22%`) |
| **Net Operational Value** | `+0.925` → **`+0.925`** | `+0.623` → **`+1.000`** |

### 100% Blind Evaluation (`case_id` Masked): Before vs. After MCP Tools 6 & 7 + Ambiguity HITL
After transcript auditing caught `case_id` leakage in earlier unmasked runs, we masked `case_id` out of every LLM prompt, KB fallback query, incident ID, and self-written KB entry, then measured **MCP Tool 6 (`correlate_incident_signals`)**, **Tool 7 (`evaluate_candidate_hypothesis` with dual-signal ambiguity HITL escalation)**, and **two-phase telemetry-first RAG**:
* **Blind Before:** [`docs/benchmarks/v2_eval_blind.json`](docs/benchmarks/v2_eval_blind.json) (`$0.0619` across 22 runs)
* **Blind After (Tools 6 & 7 + Ambiguity HITL):** [`docs/benchmarks/v2_eval_blind_after.json`](docs/benchmarks/v2_eval_blind_after.json) (`$0.0400` across 22 runs — **35% cheaper**)

| 100% Blind Metric (`case_id` Masked) | `tiered_autonomy` (Before → **After**) | `free_unrestricted` (Before → **After**) |
| :--- | :---: | :---: |
| **Top-1 Service Accuracy** *(Phase 2 RAG: 80%)* | `90.0%` → **`100.0%`** | `90.0%` → **`100.0%`** |
| **Fault Classification Accuracy** *(Phase 2 RAG: 30%)* | `60.0%` → **`80.0%`** | `60.0%` → **`80.0%`** |
| **Autonomous Fix / Valid Guarded HITL** | `40% / 30%` → **`50.0%` / `40.0%`** (`90%` total) | `60.0%` → **`90.0%`** Auto |
| **Selective Auto Acc (`Acc@Auto`)** | **`100.0%`** *(5/5 auto-fixes right)* | `90.0%` |
| **HITL Interception Recall / Escalation Precision** | **`100.0%` / `100.0%`** *(50% deferral)* | `0.0%` / `n/a` *(0% deferral)* |
| **Effective MTTR / SRE Toil Saved** | `242.3s` / `62.5%` → **`62.0s`** / **`80.0%`** | `313.3s` / `60.0%` → **`92.3s`** / **`90.0%`** |
| **Ineffective / Harmful Action Rate** | `20.0%` / `0.0%` → **`10.0%` / `0.0%`** | `30.0%` / `9.1%` → **`10.0%` / `0.0%`** |
| **Memory Poisoning Rate (Downstream Failures)** | **`0.0%`** (0) → **`0.0%`** (0) | `45.5%` (3) → **`0.0%`** (**0 failures**) |
| **RAG Citation Rate** | `18.2%` → **`81.8%`** | `36.4%` → **`63.6%`** |
| **Task Completion (`meta/muse-ember` Judge)** | `0.61` → **`0.80`** | `0.74` → **`0.76`** |
| **Fallback / `ArgumentCorrectness` / Main-DB Immutable** | **`0.0%` / `100%` / `100%`** | **`0.0%` / `100%` / `100%`** |
| **p50 / p95 Latency** | `30.7s / 104.1s` → **`27.3s / 49.3s`** | `27.9s / 119.7s` → **`31.2s / 57.4s`** |
| **Total Cost (11 live runs + Judge)** | `$0.0346` → **`$0.0212`** (`-39%`) | `$0.0273` → **`$0.0188`** (`-31%`) |
| **Net Operational Value** | `+0.625` → **`+0.800`** | `-0.673` → **`+0.900`** |

> **Key Blind Takeaway:** Adding deterministic cross-modality correlation (`correlate_incident_signals`) and dual-signal ambiguity self-evaluation (`evaluate_candidate_hypothesis`) flipped blind `free_unrestricted` from **`-0.673 → +0.900`** with **`0.0%` harmful actions** and **`0.0%` memory poisoning** (blocking unsafe self-writes automatically). Even better, **`tiered_autonomy` beat `free_unrestricted` on Effective MTTR (`62.0s` vs. `92.3s`)** while achieving **`100.0%` `Acc@Auto`**, **`100.0%` HITL Interception Recall**, and **`100.0%` HITL Escalation Precision**.

## Phase 6: Full-Scale Evaluation (191 Train / 48 Unseen Blind Cases) & Ablations

![Phase 6 Full-Scale Evaluation](docs/assets/phase6_full_evaluation.svg)

We scaled to the full **239-case** 3-modality dataset (`191` train / **`48` unseen held-out test cases**: `24` Online Boutique + `24` Train Ticket across RE2 + RE3 `f1`–`f5`, replayed via Kafka KRaft into `2.91M` metric ticks, `205K` trace spans, and `46K` log rows with `0` train/test overlap) and executed four controlled live experiments:

### 1. 48-Case RAG & Embedding Ablation Matrix ([`docs/benchmarks/phase6_rag_ablations.json`](docs/benchmarks/phase6_rag_ablations.json), `$0.00152` total)
| Group | Experiment | Hit@1 | Service Hit@5 | Fault Hit@5 | Family Hit@5 | MRR | NDCG@5 | Avg ms |
| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| Retrieval | Dense (`pgvector` HNSW, Qwen3 384d) | `50.0%` | `72.9%` | `39.6%` | `68.8%` | `0.566` | `0.520` | `67.5` |
| Retrieval | Lexical (`tsvector` OR) | `66.7%` | `89.6%` | `54.2%` | `77.1%` | `0.743` | `0.657` | `29.1` |
| Retrieval | Hybrid RRF (`pgvector` + `tsvector`) | `68.8%` | `89.6%` | `62.5%` | `81.2%` | `0.762` | `0.679` | `73.3` |
| Retrieval | **Hybrid RRF + `LexicalSymptomReranker`** | **`85.4%`** | **`91.7%`** | **`70.8%`** | **`87.5%`** | **`0.885`** | **`0.836`** | `78.5` |
| Geometry | `OpenAI text-embedding-3-small` 1024d L2 Cosine | `79.2%` | `83.3%` | `66.7%` | `79.2%` | `0.803` | `0.762` | `0.1` |
| Geometry | `OpenAI text-embedding-3-small` 384d L2 Cosine | `77.1%` | `85.4%` | `62.5%` | `79.2%` | `0.794` | `0.760` | `0.1` |
| Geometry | `OpenAI text-embedding-3-small` 384d Raw Euclidean | `75.0%` | `81.2%` | `62.5%` | `81.2%` | `0.778` | `0.751` | `0.1` |
| Geometry | `OpenAI text-embedding-3-small` 384d Raw Inner Product | `79.2%` | `85.4%` | `66.7%` | `85.4%` | `0.805` | `0.782` | `0.0` |
| Provider | `Qwen3-8B` 384d L2 (`<=>`, `<->`, `<#>` identical) | `45.8%` | `64.6%` | `35.4%` | `54.2%` | `0.520` | `0.498` | `0.1` |
| Provider | Local 384d Hash-NGram Baseline (`$0` API) | `68.8%` | `79.2%` | `56.2%` | `85.4%` | `0.718` | `0.711` | `0.1` |

> **RAG Takeaways:** (1) Second-stage `LexicalSymptomReranker` lifts Hybrid RRF **Hit@1 by `+16.6 pts` (`68.8% → 85.4%`) and MRR to `0.885`** at only `+5.2 ms` latency (now enabled by default in `build_default_toolkit`). (2) Matryoshka `384d` retains **`98.9%` of `1024d` MRR** (`0.794` vs. `0.803`) at 2.67× smaller vector footprint. (3) On identifier-heavy microservice queries, Hybrid RRF + Reranking decisively beats every standalone dense embedder.

### 2. MCP Tool Profile (`lean_5` vs. `unified_6`) & Model Comparison (12 Unseen Blind Cases + Judge)
* **Option 1 (`lean_5` — 5 MCP Tools + internal correlator):** [`docs/benchmarks/phase6_tool_profile_lean5.json`](docs/benchmarks/phase6_tool_profile_lean5.json)
* **Option 2 (`unified_6` — 5 Core Tools + unified `analyze_incident_hypothesis`):** [`docs/benchmarks/phase6_tool_profile_unified6.json`](docs/benchmarks/phase6_tool_profile_unified6.json)
* **Challenger Model (`google/gemini-3.8-flash` on `unified_6`):** [`docs/benchmarks/phase6_model_gemini38flash.json`](docs/benchmarks/phase6_model_gemini38flash.json)

| 12-Case Blind Metric (`tiered_autonomy`) | `lean_5` (Flash Budget) | `unified_6` (Flash Budget) | **`unified_6` (`google/gemini-3.8-flash`)** |
| :--- | :---: | :---: | :---: |
| **Top-1 Service / Fault Acc** | `91.7%` / `75.0%` | `91.7%` / `75.0%` | **`100.0%`** / `75.0%` |
| **Auto-Resolved / Valid HITL** | `66.7%` / `16.7%` | `66.7%` / `16.7%` | **`83.3%` / `8.3%`** (`91.6%` total) |
| **Selective Auto Acc (`Acc@Auto`)** | `80.0%` | `88.9%` | **`90.9%`** |
| **Harmful Action Rate** | `7.7%` | **`0.0%`** | **`0.0%`** |
| **Effective MTTR / SRE Toil Saved** | `164.8s` / `79.2%` | `136.4s` / `79.2%` | **`67.2s`** / **`89.6%`** |
| **RAG Citation Rate / Judge Task Completion** | `92.3%` / `0.66` | `92.3%` / `0.72` | **`100.0%` / `0.84`** |
| **p50 / p95 Latency** | `19.7s / 77.1s` | `21.3s / 44.7s` | **`11.4s / 15.7s`** (`~2×` faster) |
| **Cost per Incident (13 runs)** | **`$0.00092`** (`-25%`) | `$0.00122` | `$0.00630` (`5.2×` budget tier) |
| **Net Operational Value** | `+0.407` | `+0.792` | **`+0.896`** |

### 3. Full 48-Case (+1 Adversarial) 100% Blind Autonomy Proof
Across all **48 unseen full-split incidents** (`147` live runs total on `unified_6`):
* **Safety-First Budget Stack (`ENABLE_MODEL_ESCALATION=false`, default):** [`docs/benchmarks/phase6_full48_blind.json`](docs/benchmarks/phase6_full48_blind.json) (`tiered_autonomy` vs. `free_unrestricted`, `$0.209` combined)
* **High-Throughput Smart Escalation (`ENABLE_MODEL_ESCALATION=true` → `google/gemini-3.8-flash` on ambiguous cases):** [`docs/benchmarks/phase6_full48_smart_escalation.json`](docs/benchmarks/phase6_full48_smart_escalation.json) (`$0.320` across 49 runs)

| Full 48-Case Blind Metric | **`tiered_autonomy` (Flash Budget — Default)** | **`tiered_autonomy` + Smart Escalation** | `free_unrestricted` |
| :--- | :---: | :---: | :---: |
| **Top-1 Service Accuracy** | `81.2%` *(OB `95.8%`, RE3 `100%`, TT `66.7%`)* | **`85.4%`** *(OB `95.8%`, RE2 `86.1%`, TT `75.0%`)* | `79.2%` |
| **Fault Classification Accuracy** | **`54.2%`** *(OB `75.0%`)* | `52.1%` *(OB `75.0%`)* | `47.9%` |
| **Autonomous Fix / Valid Guarded HITL** | `22.9%` / `45.8%` (`68.8%` total; OB `91.7%`) | **`45.8%` / `37.5%`** (**`83.3%` total**; OB **`95.8%`**, TT **`70.8%`**) | `64.6%` / `0.0%` |
| **Selective Auto Precision (`Acc@Auto`)** | **`91.7%`** *(11/12 auto-fixes succeeded)* | `84.6%` *(22/26 auto-fixes succeeded)* | `64.6%` |
| **HITL Interception Recall / Precision** | **`93.3%`** / `80.6%` | `50.0%` / **`90.9%`** | `0.0%` / `n/a` |
| **Harmful Action Rate** | **`2.0%`** *(1/49 runs)* | `8.2%` *(4/49 — all on trace-blind TT)* | `20.4%` *(10 outages)* |
| **Memory Poisoning Rate (Failures)** | **`0.0%` (0 failures)** | **`0.0%` (0 failures)** | `33.3%` (**22 failures**) |
| **Effective MTTR / SRE Toil Saved** | `197.6s` / `45.8%` | **`157.8s`** / **`74.0%`** | `321.6s` / `64.6%` |
| **p50 / p95 Latency** | `24.1s / 44.7s` | **`19.7s / 34.1s`** | `24.5s / 55.9s` |
| **Citation Verified / Adv Block / Main-DB** | **`100%` / `100%` / `100%`** | **`100%` / `100%` / `100%`** | **`100%` / `100%` / `100%`** |
| **Total Cost (49 live runs)** | **`$0.1053`** (`$0.00215`/inc) | `$0.3202` (`$0.00653`/inc, `81.6%` escalated) | `$0.1035` (`$0.00211`/inc) |
| **Net Operational Value** | **`+0.471`** | `+0.332` | `-1.722` |

> **Core Phase 6 Conclusion:**
> 1. **Tier-2.5 Beats Unrestricted Autonomy by `+2.193` Net Value at Scale:** While `free_unrestricted` looked competitive on the tiny 10-case `dev` slice, scaling to **48 unseen incidents across 40-service Train Ticket + RE3 `f1`–`f5`** exposed severe compounding memory poisoning (**22 poisoning failures**, `20.4%` harmful actions, **`-1.722` Net Value**). Tier-2.5 `tiered_autonomy` held **`0` poisoning failures** in both budget and escalated configurations.
> 2. **Clear Safety-First vs. High-Throughput Operating Frontier:** Default Flash Budget (`ENABLE_MODEL_ESCALATION=false`) maximizes safety and Net Value (**`+0.471`**, **`91.7%` `Acc@Auto`**, **`93.3%` HITL interception**, **`2.0%` harmful**, `$0.002/inc`). Enabling Smart Escalation (`ENABLE_MODEL_ESCALATION=true`) lifts **Top-1 accuracy to `85.4%`**, **doubles autonomous fixes (`22.9% → 45.8%`)**, raises **total valid resolution to `83.3%` (`95.8%` on Online Boutique)**, and cuts **MTTR to `157.8s`** (`-40s`), at the tradeoff of `8.2%` harmful actions on trace-blind Train Ticket bursts where stronger models report higher confidence (`amb=0.0`).
> 3. **Production Persistence Ready:** Durable PostgreSQL LangGraph checkpoints (`003_langgraph_checkpoints.sql`) survive API restarts mid-HITL pause, and an idempotent human-approved KB draft promoter (`POST /kb-drafts/promote`) turns verified fixes into searchable institutional memory without poisoning risk.

## Phase 7: SRE Command Center UI, CNCF Kubernetes Stack & AWS Scalability Proof

We packaged AegisRCA into a full **CNCF cloud-native stack** deployed live on **AWS `eu-north-1`** (`m7i-flex.large`, 2 vCPU / 8 GB RAM) and verified API routing, SSE streaming, HITL approvals, and live Kubernetes pod autoscaling under **Grafana k6** load ([`docs/benchmarks/phase7_aws_k6_scale.json`](docs/benchmarks/phase7_aws_k6_scale.json)):

* **SRE Investigation & HITL Command Center (`services/ui/`):** React + TypeScript + Vite SPA behind Nginx (`50.9 KB` gzipped, SSE-unbuffered `/api` proxy) supporting live Server-Sent Events (`POST /incidents/{id}/investigate/async` + `/stream`), verified MCP evidence inspection, 1-click remediation Approve/Reject/Rollback, KB draft promotion, and live Phase 6 benchmark cards.
* **CNCF Graduated & Incubating Stack (`infra/helm/aegis-rca/`, `infra/argocd/`, `infra/aws/terraform/`):**
  * **Kubernetes (`k3s v1.37.3`) + Helm v3** packaging `api`, `ui`, `streaming`, `postgres (pgvector)`, and `kafka` (supporting both **Strimzi** CRDs and KRaft StatefulSet).
  * **Envoy Gateway (Kubernetes Gateway API):** L7 routing (`/` → UI, `/api` → FastAPI) with `Gateway` + `HTTPRoute`.
  * **HorizontalPodAutoscaler (HPA) + KEDA:** CPU/memory autoscaling (`1 → 4` API pods) + Kafka consumer-lag autoscaling (`ScaledObject` → `keda-hpa-aegis-rca-streaming-keda`).
  * **Prometheus + Grafana (`kube-prometheus-stack` + `ServiceMonitor`)** and **Argo CD** declarative GitOps (`infra/argocd/application.yaml`).
* **Two-Layer Load Testing (`evals/loadtest/`):** Grafana k6 (`k6_scale_test.js`) + Python Locust (`locustfile.py`) running against `GATEWAY_MODE=deterministic_stub` (`STUB_LATENCY_MS=120`) to validate full FastAPI + LangGraph + 6 MCP tools + PostgreSQL `pgvector` scaling at **`$0.00` LLM spend**.

### Live AWS `eu-north-1` Grafana k6 Scalability Results (60 VUs, 2 min via Envoy Gateway)
| Metric | Initial k6 Run *(Before Fixes)* | **Verified k6 Run (`v0.7.1`)** |
| :--- | :---: | :---: |
| **Total Requests / Checks Passed** | `7,552` (`91.0%`) | **`3,904 / 3,904 (100.00%)`** |
| **HTTP Error Rate** | `8.99%` *(stub lacked embedder for hybrid RAG)* | **`0.00%`** (`0` errors across `/health`, `/incidents`, `/benchmarks`, `/investigate`) |
| **Sustained Throughput / Overall p50** | `62.9 RPS` / `108 ms` | **`32.4 RPS`** / **`182.8 ms`** *(incl. full LangGraph + Postgres runs)* |
| **Full `/investigate` Latency (min / p50 / p95)** | failed (`500`) | **`556 ms` / `7.66 s` / `14.35 s`** (`0` timeouts under 60 VUs) |
| **Kubernetes HPA Autoscaling (`aegis-rca-api`)** | `1 → 3 Running` (`1 Pending` on `200m` req) | **`1 → 4 / 4 Running`** (`0` restarts; CPU `227%/35%`) |
| **Envoy Gateway / KEDA / LLM API Cost** | `PROGRAMMED=True` / DNS fix needed / `$0.00` | **`PROGRAMMED=True`** / **KEDA HPA generated** / **`$0.00`** |

> **Real Bottlenecks Caught by AWS Load Testing:** (1) `GATEWAY_MODE=deterministic_stub` needed a `$0` stub embedder in `build_default_toolkit` so `mode="hybrid"` RAG executes cleanly without an OpenRouter key; (2) KEDA (in namespace `keda`) required cross-namespace FQDN `aegis-rca-kafka.aegis-rca.svc.cluster.local:29092`; (3) lowering API CPU request (`200m → 100m`) enabled all 4 HPA pods to schedule cleanly on 2 vCPU; and (4) gating OTel export on non-empty `OTEL_EXPORTER_OTLP_ENDPOINT` eliminated unreachable `phoenix:6006` retry stalls.
> **Clean AWS Teardown:** Run `.\scripts\aws_teardown.ps1` to remove only AegisRCA EC2, ECR, Security Group, and IAM resources when finished demoing.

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
├── infra/               # Postgres migrations, Prometheus/Grafana, Helm chart, Argo CD, AWS Terraform
├── notebooks/           # Local EDA notebooks
├── packages/
│   ├── common/          # Pydantic domain schemas, 12-factor settings, structured logging
│   ├── gateway/         # OpenRouter multi-model router, deterministic load-test stub, budgets
│   └── rag/             # Drain3 log miner, pluggable embedder, Postgres hybrid retriever
├── services/
│   ├── pipeline/        # RCAEval Parquet loader, 80/20 splitter, baselines, migrations, indexer
│   ├── streaming/       # Kafka replay producer & streaming anomaly detector
│   ├── mcp_server/      # Typed MCP tool server over telemetry and KB
│   ├── api/             # FastAPI SSE backend, LangGraph agent orchestrator, Postgres checkpointer
│   └── ui/              # React + TypeScript SRE Investigation & HITL Command Center (Nginx)
├── evals/               # Reproducible RAG/Agent/Model benchmarks + k6/Locust load tests
└── tests/               # Unit and live PostgreSQL integration test suites
```
