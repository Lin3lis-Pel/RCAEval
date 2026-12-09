# ADR-0003: Sandboxed Agent Write Proposals, Citation Gating & HITL Approval

## Status
Accepted

## Context
Standard single-shot Hybrid RAG reached 80% Top-1 root-cause service localization on held-out `RCAEval` incidents but stalled at 30% fault classification accuracy because static text retrieval cannot walk distributed trace spans or compare multi-service metric onset timestamps. Moving to a LangGraph agent over typed MCP tools unlocks multi-step investigation, and extending the agent beyond read-only reporting to propose remediations and knowledge-base improvements captures higher real-world AIOps value.

However, letting an LLM mutate primary tables (`service_baselines`, `historical_postmortems`, `kb_documents`) or execute arbitrary operational commands directly creates three concrete risks:
1. **Self-inflicted outage blast radius:** Acting on an incorrect root-cause hypothesis (e.g., restarting an upstream caller instead of the failing leaf) amplifies downtime.
2. **Memory poisoning:** Auto-writing unverified diagnoses back into `historical_postmortems` contaminates future RAG retrievals with model hallucinations.
3. **Indirect prompt injection via telemetry:** Container logs contain untrusted external strings; exposed SQL or shell tools turn logged payloads into destructive execution paths.

## Decision
Keep the **5 MCP diagnostic tools strictly read-only**, and introduce a **Tier-2 Sandboxed Write & Human-in-the-Loop (HITL) Architecture** inside our existing PostgreSQL 16 database (`002_agent_sandbox_and_actions.sql`):

1. **Primary Database Immutability:** The agent never writes to `service_baselines`, `historical_postmortems`, `kb_documents`, or `log_templates`. All agent-authored outputs go strictly to isolated staging tables (`remediation_proposals`, `kb_staging_drafts`) plus an append-only `agent_action_audit` log.
2. **Typed Allowlisted Actions:** Only bounded, domain-typed remediation actions are permitted (`scale_replicas`, `restart_service`, `rollback_release`, `apply_circuit_breaker`, `draft_postmortem`). Arbitrary SQL and shell execution remain forbidden.
3. **Citation-Before-Action Gate:** A deterministic Python `CitationVerifier` validates every cited service, metric, timestamp, trace/span ID, and knowledge-base item ID against the exact MCP tool payloads collected in that investigation run. Ungrounded reports trigger a bounded correction pass and block any write proposal.
4. **Policy & Blast-Radius Gate:** Deterministic policy checks verify target service membership in the system topology, parameter bounds (e.g., replica ceilings), cooldown windows, and risk tiers (`low` draft vs. `medium`/`high` operational action).
5. **LangGraph `interrupt()` HITL & Dry-Run Mode:** Operational proposals pause at a LangGraph checkpoint for explicit SRE `approve` / `reject` / `rollback` decisions via FastAPI. Automated evaluation harnesses can run in non-destructive `dry_run` mode and score **Action Correctness**, **Adversarial Guardrail Block Rate**, and **Main-DB Immutability** objectively against `RCAEval` ground truth.

## Consequences
* **Positive:** Demonstrates production-grade agent safety, hallucination gating, HITL state resumption, and objective execution benchmarking while preserving our single-PostgreSQL and zero-leakage invariants.
* **Trade-off:** Operational actions require human approval (Tier-2 autonomy) rather than fully unattended Tier-3 auto-remediation until Phase 6 benchmarks establish sufficiently high fault-classification precision.
