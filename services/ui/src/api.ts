import type {
  BenchmarksResponse,
  HealthResponse,
  IncidentDetailResponse,
  IncidentSummary,
  KBStagingDraft,
  RemediationProposal,
} from "./types";

const API_BASE = (import.meta.env.VITE_API_BASE_URL || "/api").replace(/\/$/, "");

async function requestJson<T>(path: string, init?: RequestInit): Promise<T> {
  const res = await fetch(`${API_BASE}${path}`, {
    headers: { "Content-Type": "application/json", ...(init?.headers || {}) },
    ...init,
  });
  if (!res.ok) {
    const detail = await res.text();
    throw new Error(`${res.status} ${res.statusText}: ${detail.slice(0, 200)}`);
  }
  return (await res.json()) as T;
}

export const api = {
  baseUrl: API_BASE,
  health: () => requestJson<HealthResponse>("/health"),
  readyz: () => requestJson<{ status: string }>("/readyz"),
  listIncidents: (limit = 40) =>
    requestJson<{ incidents: IncidentSummary[] }>(`/incidents?limit=${limit}`),
  getIncident: (incidentId: string) =>
    requestJson<IncidentDetailResponse>(`/incidents/${encodeURIComponent(incidentId)}`),
  triggerAsync: (
    incidentId: string,
    payload: {
      case_id: string;
      system: string;
      affected_services: string[];
      trigger_signals: string[];
      severity: string;
      auto_dry_run: boolean;
    },
  ) =>
    requestJson<{ incident_id: string; status: string; stream_url: string }>(
      `/incidents/${encodeURIComponent(incidentId)}/investigate/async`,
      { method: "POST", body: JSON.stringify(payload) },
    ),
  listProposals: (limit = 50) =>
    requestJson<{ proposals: RemediationProposal[] }>(`/proposals?limit=${limit}`),
  decideProposal: (
    proposalId: string,
    body: { decision: "approve" | "reject" | "rollback"; actor: string; note: string },
  ) =>
    requestJson<{ proposal: RemediationProposal; resumed_langgraph_hitl: boolean }>(
      `/proposals/${encodeURIComponent(proposalId)}/decision`,
      { method: "POST", body: JSON.stringify(body) },
    ),
  listKBDrafts: (limit = 50) =>
    requestJson<{ kb_drafts: KBStagingDraft[] }>(`/kb-drafts?limit=${limit}`),
  decideKBDraft: (
    draftId: string,
    body: { decision: "approve" | "reject"; actor: string; note: string },
  ) =>
    requestJson<{ draft: KBStagingDraft }>(
      `/kb-drafts/${encodeURIComponent(draftId)}/decision`,
      { method: "POST", body: JSON.stringify(body) },
    ),
  promoteKBDrafts: (actor: string) =>
    requestJson<{
      promoted_draft_ids: string[];
      skipped_unverified_ids: string[];
      embedded_count: number;
    }>(`/kb-drafts/promote?actor=${encodeURIComponent(actor)}`, { method: "POST" }),
  benchmarks: () => requestJson<BenchmarksResponse>("/benchmarks"),
  streamUrl: (incidentId: string) =>
    `${API_BASE}/incidents/${encodeURIComponent(incidentId)}/stream`,
};
