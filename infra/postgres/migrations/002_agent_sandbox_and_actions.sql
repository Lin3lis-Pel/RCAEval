-- Sandboxed agent write tables for Tier-2 HITL remediation proposals, staged KB drafts,
-- and append-only guardrail audit records.
--
-- Rationale: keeping agent-authored writes isolated from `service_baselines`,
-- `historical_postmortems`, and `kb_documents` prevents memory poisoning and preserves
-- strict 80/20 zero-leakage guarantees until explicit human approval/promotion.

CREATE TABLE IF NOT EXISTS remediation_proposals (
    proposal_id TEXT PRIMARY KEY,
    incident_id TEXT NOT NULL REFERENCES incidents (incident_id) ON DELETE CASCADE,
    report_id TEXT NOT NULL REFERENCES rca_reports (report_id) ON DELETE CASCADE,
    case_id TEXT NOT NULL,
    system TEXT NOT NULL,
    action_type TEXT NOT NULL,
    target_service TEXT NOT NULL,
    parameters JSONB NOT NULL DEFAULT '{}'::jsonb,
    risk_tier TEXT NOT NULL,
    status TEXT NOT NULL DEFAULT 'pending_approval',
    citations_verified BOOLEAN NOT NULL DEFAULT FALSE,
    policy_checks JSONB NOT NULL DEFAULT '[]'::jsonb,
    dry_run_summary TEXT NOT NULL DEFAULT '',
    rollback_plan JSONB NOT NULL DEFAULT '{}'::jsonb,
    rationale TEXT NOT NULL DEFAULT '',
    decided_by TEXT,
    decision_note TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    decided_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_remediation_proposals_incident ON remediation_proposals (incident_id);
CREATE INDEX IF NOT EXISTS idx_remediation_proposals_status ON remediation_proposals (status);
CREATE INDEX IF NOT EXISTS idx_remediation_proposals_target ON remediation_proposals (system, target_service, created_at DESC);

CREATE TABLE IF NOT EXISTS kb_staging_drafts (
    draft_id TEXT PRIMARY KEY,
    incident_id TEXT NOT NULL REFERENCES incidents (incident_id) ON DELETE CASCADE,
    report_id TEXT NOT NULL REFERENCES rca_reports (report_id) ON DELETE CASCADE,
    case_id TEXT NOT NULL,
    system TEXT NOT NULL,
    root_cause_service TEXT NOT NULL,
    fault_category TEXT NOT NULL,
    title TEXT NOT NULL,
    summary TEXT NOT NULL,
    remediation_steps JSONB NOT NULL DEFAULT '[]'::jsonb,
    citations_verified BOOLEAN NOT NULL DEFAULT FALSE,
    status TEXT NOT NULL DEFAULT 'draft',
    reviewed_by TEXT,
    review_note TEXT,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW(),
    reviewed_at TIMESTAMPTZ
);
CREATE INDEX IF NOT EXISTS idx_kb_staging_drafts_incident ON kb_staging_drafts (incident_id);
CREATE INDEX IF NOT EXISTS idx_kb_staging_drafts_status ON kb_staging_drafts (status);

CREATE TABLE IF NOT EXISTS agent_action_audit (
    audit_id BIGSERIAL PRIMARY KEY,
    incident_id TEXT NOT NULL,
    proposal_id TEXT,
    draft_id TEXT,
    event_type TEXT NOT NULL,
    actor TEXT NOT NULL,
    outcome TEXT NOT NULL,
    details JSONB NOT NULL DEFAULT '{}'::jsonb,
    created_at TIMESTAMPTZ NOT NULL DEFAULT NOW()
);
CREATE INDEX IF NOT EXISTS idx_agent_action_audit_incident ON agent_action_audit (incident_id, created_at DESC);
