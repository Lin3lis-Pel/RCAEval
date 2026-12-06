-- Unified PostgreSQL 16 schema for telemetry windows, service baselines, incident state,
-- hybrid RAG (pgvector HNSW + tsvector GIN), and automated evaluation tracking.
--
-- Vector dimension rationale: 384 dims aligns with zero-cost local BAAI/bge-small-en-v1.5
-- as well as Matryoshka-truncated API embeddings (e.g., text-embedding-3-small at 384 dims).
-- HNSW is chosen over IVFFlat because HNSW can be created on empty tables without a training
-- pass and maintains strong recall as incremental postmortems/templates are inserted.

CREATE EXTENSION IF NOT EXISTS vector;

-- 1. Historical Service Baselines (strictly populated from the 80% train split)
CREATE TABLE IF NOT EXISTS service_baselines (
    system TEXT NOT NULL,
    service TEXT NOT NULL,
    metric_name TEXT NOT NULL,
    mean DOUBLE PRECISION NOT NULL,
    std DOUBLE PRECISION NOT NULL,
    p50 DOUBLE PRECISION NOT NULL,
    p95 DOUBLE PRECISION NOT NULL,
    p99 DOUBLE PRECISION NOT NULL,
    sample_count BIGINT NOT NULL,
    source_case_count INTEGER NOT NULL,
    -- Provenance array enables automated CI/Phase 2 assertions verifying zero test-set leakage.
    source_case_ids TEXT[] NOT NULL DEFAULT '{}',
    computed_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (system, service, metric_name)
);

-- 2. Live Rolling Telemetry Windows (populated by Kafka streaming consumers)
CREATE TABLE IF NOT EXISTS live_metrics (
    id BIGSERIAL PRIMARY KEY,
    case_id TEXT NOT NULL,
    system TEXT NOT NULL,
    ts BIGINT NOT NULL,
    service TEXT NOT NULL,
    metrics JSONB NOT NULL,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_live_metrics_case_ts ON live_metrics (case_id, ts);
CREATE INDEX IF NOT EXISTS idx_live_metrics_case_service_ts ON live_metrics (case_id, service, ts);

CREATE TABLE IF NOT EXISTS live_logs (
    id BIGSERIAL PRIMARY KEY,
    case_id TEXT NOT NULL,
    system TEXT NOT NULL,
    ts BIGINT NOT NULL,
    container_name TEXT NOT NULL,
    message TEXT NOT NULL,
    template_id TEXT,
    message_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', message)) STORED,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_live_logs_case_ts ON live_logs (case_id, ts);
CREATE INDEX IF NOT EXISTS idx_live_logs_case_container_ts ON live_logs (case_id, container_name, ts);
CREATE INDEX IF NOT EXISTS idx_live_logs_message_tsv ON live_logs USING GIN (message_tsv);

CREATE TABLE IF NOT EXISTS live_traces (
    id BIGSERIAL PRIMARY KEY,
    case_id TEXT NOT NULL,
    system TEXT NOT NULL,
    start_time_ms BIGINT NOT NULL,
    trace_id TEXT NOT NULL,
    span_id TEXT NOT NULL,
    parent_span_id TEXT,
    service_name TEXT NOT NULL,
    method_name TEXT,
    operation_name TEXT,
    duration_ms DOUBLE PRECISION NOT NULL,
    status_code INTEGER,
    ingested_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_live_traces_case_ts ON live_traces (case_id, start_time_ms);
CREATE INDEX IF NOT EXISTS idx_live_traces_case_trace ON live_traces (case_id, trace_id);
CREATE INDEX IF NOT EXISTS idx_live_traces_case_service_ts ON live_traces (case_id, service_name, start_time_ms);

-- 3. Incident Lifecycle & Grounded RCA Reports
CREATE TABLE IF NOT EXISTS incidents (
    incident_id TEXT PRIMARY KEY,
    case_id TEXT NOT NULL,
    system TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'OPEN',
    severity TEXT NOT NULL DEFAULT 'high',
    detected_at TIMESTAMPTZ NOT NULL,
    affected_services TEXT[] NOT NULL,
    trigger_signals TEXT[] NOT NULL,
    cloudevent JSONB NOT NULL,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_incidents_case_id ON incidents (case_id);
CREATE INDEX IF NOT EXISTS idx_incidents_status ON incidents (status);

CREATE TABLE IF NOT EXISTS rca_reports (
    report_id TEXT PRIMARY KEY,
    incident_id TEXT NOT NULL REFERENCES incidents (incident_id) ON DELETE CASCADE,
    case_id TEXT NOT NULL,
    root_cause_service TEXT NOT NULL,
    fault_category TEXT NOT NULL,
    confidence DOUBLE PRECISION NOT NULL,
    ranked_candidates JSONB NOT NULL,
    report_payload JSONB NOT NULL,
    models_used TEXT[] NOT NULL,
    total_tokens INTEGER NOT NULL DEFAULT 0,
    cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    latency_ms DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_rca_reports_incident_id ON rca_reports (incident_id);
CREATE INDEX IF NOT EXISTS idx_rca_reports_case_id ON rca_reports (case_id);

-- 4. Hybrid RAG Knowledge Base (Dense pgvector HNSW + Lexical tsvector GIN)
CREATE TABLE IF NOT EXISTS kb_documents (
    doc_id TEXT PRIMARY KEY,
    source_path TEXT NOT NULL,
    doc_type TEXT NOT NULL,
    system TEXT,
    fault_category TEXT,
    title TEXT NOT NULL,
    content TEXT NOT NULL,
    metadata JSONB NOT NULL DEFAULT '{}'::jsonb,
    content_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', title || ' ' || content)) STORED,
    embedding VECTOR(384),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_kb_documents_type_system ON kb_documents (doc_type, system);
CREATE INDEX IF NOT EXISTS idx_kb_documents_tsv ON kb_documents USING GIN (content_tsv);
CREATE INDEX IF NOT EXISTS idx_kb_documents_embedding ON kb_documents USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS historical_postmortems (
    case_id TEXT PRIMARY KEY,
    system TEXT NOT NULL,
    root_cause_service TEXT NOT NULL,
    fault TEXT NOT NULL,
    fault_description TEXT NOT NULL DEFAULT '',
    summary TEXT NOT NULL,
    symptom_fingerprint JSONB NOT NULL DEFAULT '{}'::jsonb,
    summary_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', summary)) STORED,
    embedding VECTOR(384),
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_hist_postmortems_system_fault ON historical_postmortems (system, fault);
CREATE INDEX IF NOT EXISTS idx_hist_postmortems_tsv ON historical_postmortems USING GIN (summary_tsv);
CREATE INDEX IF NOT EXISTS idx_hist_postmortems_embedding ON historical_postmortems USING hnsw (embedding vector_cosine_ops);

CREATE TABLE IF NOT EXISTS log_templates (
    system TEXT NOT NULL,
    service TEXT NOT NULL,
    template_id TEXT NOT NULL,
    template_text TEXT NOT NULL,
    sample_count BIGINT NOT NULL DEFAULT 0,
    error_rate DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    template_tsv TSVECTOR GENERATED ALWAYS AS (to_tsvector('english', template_text)) STORED,
    embedding VECTOR(384),
    updated_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    PRIMARY KEY (system, service, template_id)
);
CREATE INDEX IF NOT EXISTS idx_log_templates_tsv ON log_templates USING GIN (template_tsv);
CREATE INDEX IF NOT EXISTS idx_log_templates_embedding ON log_templates USING hnsw (embedding vector_cosine_ops);

-- 5. Experiment & Benchmark Tracking
CREATE TABLE IF NOT EXISTS eval_runs (
    run_id TEXT PRIMARY KEY,
    experiment_name TEXT NOT NULL,
    architecture TEXT NOT NULL,
    retrieval_mode TEXT NOT NULL,
    model_fast TEXT NOT NULL,
    model_reasoning TEXT NOT NULL,
    model_judge TEXT NOT NULL,
    profile TEXT NOT NULL,
    metrics JSONB NOT NULL DEFAULT '{}'::jsonb,
    total_cost_usd DOUBLE PRECISION NOT NULL DEFAULT 0.0,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);

CREATE TABLE IF NOT EXISTS eval_case_results (
    id BIGSERIAL PRIMARY KEY,
    run_id TEXT NOT NULL REFERENCES eval_runs (run_id) ON DELETE CASCADE,
    case_id TEXT NOT NULL,
    ground_truth_service TEXT NOT NULL,
    ground_truth_fault TEXT NOT NULL,
    predicted_service TEXT NOT NULL,
    predicted_fault TEXT NOT NULL,
    top_k_services TEXT[] NOT NULL,
    top1_hit BOOLEAN NOT NULL,
    top3_hit BOOLEAN NOT NULL,
    reciprocal_rank DOUBLE PRECISION NOT NULL,
    citation_faithfulness DOUBLE PRECISION,
    latency_ms DOUBLE PRECISION NOT NULL,
    cost_usd DOUBLE PRECISION NOT NULL,
    details JSONB NOT NULL DEFAULT '{}'::jsonb
);
CREATE INDEX IF NOT EXISTS idx_eval_case_results_run_id ON eval_case_results (run_id);
