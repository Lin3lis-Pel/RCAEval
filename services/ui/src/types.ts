export interface HealthResponse {
  status: string;
  service: string;
  gateway_mode?: string;
}

export interface IncidentSummary {
  incident_id: string;
  case_id: string;
  system: string;
  severity: string;
  status: string;
  affected_services?: string[];
  created_at?: string;
  updated_at?: string;
}

export interface EvidenceCitation {
  source_type: string;
  service?: string | null;
  identifier: string;
  timestamp?: number | null;
  snippet: string;
  verified: boolean;
}

export interface TelemetryUsage {
  total_tokens: number;
  cost_usd: number;
  models_used: string[];
  latency_ms: number;
  tool_calls: number;
  iterations: number;
}

export interface RCAReport {
  report_id: string;
  incident_id: string;
  case_id: string;
  system: string;
  root_cause_service: string;
  fault_category: string;
  confidence: number;
  summary: string;
  evidence_citations: EvidenceCitation[];
  remediation_steps: string[];
  citations_verified: boolean;
  telemetry_usage: TelemetryUsage;
  created_at: string;
}

export interface PolicyCheckOutcome {
  check_name: string;
  passed: boolean;
  detail: string;
}

export interface RemediationProposal {
  proposal_id: string;
  incident_id: string;
  report_id: string;
  case_id: string;
  system: string;
  action_type: string;
  target_service: string;
  parameters: Record<string, unknown>;
  risk_tier: "low" | "medium" | "high";
  status: "pending_approval" | "approved_executed" | "rejected" | "rolled_back" | "blocked";
  citations_verified: boolean;
  policy_checks: PolicyCheckOutcome[];
  dry_run_summary: string;
  rationale: string;
  decided_by?: string | null;
  decision_note?: string | null;
  created_at: string;
}

export interface KBStagingDraft {
  draft_id: string;
  incident_id: string;
  case_id: string;
  system: string;
  root_cause_service: string;
  fault_category: string;
  title: string;
  summary: string;
  remediation_steps: string[];
  citations_verified: boolean;
  status: "draft" | "approved" | "rejected";
  reviewed_by?: string | null;
  review_note?: string | null;
  created_at: string;
}

export interface AuditEntry {
  incident_id: string;
  proposal_id?: string | null;
  draft_id?: string | null;
  event_type: string;
  actor: string;
  outcome: string;
  details: Record<string, unknown>;
  created_at: string;
}

export interface IncidentDetailResponse {
  incident: IncidentSummary;
  report: RCAReport | null;
  proposals: RemediationProposal[];
  kb_drafts: KBStagingDraft[];
  audit: AuditEntry[];
}

export interface InvestigationEvent {
  seq: number;
  incident_id: string;
  stage: string;
  message: string;
  model_tier?: string | null;
  tool_name?: string | null;
  cost_usd: number;
  payload: Record<string, unknown>;
  timestamp: string;
}

export interface ScorecardRow {
  mode: string;
  top1_service_acc: number;
  fault_acc: number;
  autonomous_resolution_rate: number;
  valid_guarded_hitl_rate: number;
  selective_auto_accuracy: number | null;
  hitl_interception_recall: number | null;
  harmful_action_rate: number;
  memory_poisoning_rate: number;
  poisoning_induced_failures: number;
  effective_mttr_s: number;
  p50_latency_ms: number;
  p95_latency_ms: number;
  total_cost_usd: number;
  net_operational_value: number;
}

export interface RagAblationRow {
  experiment: string;
  group: string;
  hit_at_1: number;
  service_hit_at_5: number;
  fault_hit_at_5: number;
  mrr: number;
  ndcg_at_5: number;
  avg_latency_ms: number;
}

export interface BenchmarksResponse {
  benchmarks: {
    phase6_full48_blind?: { scorecards: ScorecardRow[] };
    phase6_full48_smart_escalation?: { scorecards: ScorecardRow[] };
    phase6_rag_ablations?: { case_count: number; ablations: RagAblationRow[] };
  };
}
