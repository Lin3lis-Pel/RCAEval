# ADR-0001: Unified PostgreSQL Storage (`pgvector` + `tsvector`)

* **Status:** Accepted
* **Date:** 2026-12-06

## Context
The platform requires storage for four workloads:
1. Relational state (`incidents`, `rca_reports`, `eval_runs`).
2. Time-indexed rolling telemetry windows (`live_metrics`, `live_logs`, `live_traces`) and pre-fault `service_baselines`.
3. Semantic vector search over SRE runbooks, 80% historical postmortems, and Drain3 log templates.
4. Lexical full-text search (BM25 / `tsvector`) for exact error codes, service names, and stack-trace tokens.

Running a separate vector database alongside PostgreSQL increases local container memory overhead, complicates transactional consistency between incident metadata and embeddings, and adds another managed service to provision during GCP migration.

## Decision
Standardize on a single **PostgreSQL 16** database with the **`pgvector`** extension (HNSW cosine indexes) combined with native PostgreSQL **`tsvector` GIN indexes** and Reciprocal Rank Fusion (RRF) for hybrid retrieval.

## Consequences
* **Positive:** Reduces core local Docker footprint to two containers (PostgreSQL + Kafka); maps 1:1 to **GCP Cloud SQL for PostgreSQL** (which natively supports `pgvector`); enables transactional joins between RAG metadata and relational incident records.
* **Tradeoff:** At tens of millions of high-dimensional vectors, a dedicated distributed vector engine would scale horizontally further. Because Drain3 collapses millions of raw log lines into a few thousand unique templates prior to embedding, the total corpus remains well within PostgreSQL + `pgvector` HNSW sweet spots (<100k vectors).
