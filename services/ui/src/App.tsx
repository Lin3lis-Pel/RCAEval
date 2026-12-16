import { useCallback, useEffect, useRef, useState } from "react";
import { api } from "./api";
import type {
  BenchmarksResponse,
  HealthResponse,
  IncidentDetailResponse,
  IncidentSummary,
  InvestigationEvent,
  KBStagingDraft,
  RemediationProposal,
} from "./types";

type TabKey = "incidents" | "proposals" | "kb" | "benchmarks";

const PRESETS = [
  {
    label: "Online Boutique — checkoutservice delay",
    case_id: "re2ob_checkoutservice_delay_3",
    system: "ob",
    affected_services: ["frontend", "checkoutservice"],
    trigger_signals: ["frontend_latency_p95_spike", "grpc_deadline_exceeded"],
  },
  {
    label: "Online Boutique — adservice RE3 code bug (f3)",
    case_id: "re3ob_adservice_f3_2",
    system: "ob",
    affected_services: ["frontend", "adservice"],
    trigger_signals: ["grpc_unimplemented_error", "edge_error_rate"],
  },
  {
    label: "Train Ticket — ts-auth-service login 503",
    case_id: "re3tt_ts-auth-service_f1_1",
    system: "tt",
    affected_services: ["ts-ui-dashboard", "ts-auth-service"],
    trigger_signals: ["http_503_login_burst", "latency_p95_spike"],
  },
];

function badgeClass(status: string): string {
  const s = status.toLowerCase();
  if (s.includes("approved") || s.includes("mitigated") || s === "ok" || s === "ready") {
    return "pill ok";
  }
  if (s.includes("pending") || s.includes("awaiting") || s.includes("investigating") || s === "draft") {
    return "pill warn";
  }
  if (s.includes("blocked") || s.includes("rejected") || s.includes("rolled_back")) {
    return "pill err";
  }
  return "pill info";
}

function pct(v: number | null | undefined): string {
  if (v === null || v === undefined || Number.isNaN(v)) return "n/a";
  return `${(v * 100).toFixed(1)}%`;
}

export function App() {
  const [tab, setTab] = useState<TabKey>("incidents");
  const [health, setHealth] = useState<HealthResponse | null>(null);
  const [ready, setReady] = useState<boolean | null>(null);
  const [incidents, setIncidents] = useState<IncidentSummary[]>([]);
  const [selectedId, setSelectedId] = useState<string | null>(null);
  const [detail, setDetail] = useState<IncidentDetailResponse | null>(null);
  const [proposals, setProposals] = useState<RemediationProposal[]>([]);
  const [drafts, setDrafts] = useState<KBStagingDraft[]>([]);
  const [benchmarks, setBenchmarks] = useState<BenchmarksResponse["benchmarks"] | null>(null);

  const [sseEvents, setSseEvents] = useState<InvestigationEvent[]>([]);
  const [streaming, setStreaming] = useState(false);
  const [actor, setActor] = useState("sre-oncall");
  const [presetIdx, setPresetIdx] = useState(0);
  const [notice, setNotice] = useState<string | null>(null);
  const [error, setError] = useState<string | null>(null);
  const [busy, setBusy] = useState(false);

  const sseRef = useRef<EventSource | null>(null);

  const closeStream = useCallback(() => {
    if (sseRef.current) {
      sseRef.current.close();
      sseRef.current = null;
    }
    setStreaming(false);
  }, []);

  const refreshAll = useCallback(async () => {
    try {
      const [h, inc, prop, kb] = await Promise.all([
        api.health(),
        api.listIncidents(40),
        api.listProposals(50),
        api.listKBDrafts(50),
      ]);
      setHealth(h);
      setIncidents(inc.incidents);
      setProposals(prop.proposals);
      setDrafts(kb.kb_drafts);
      api
        .readyz()
        .then(() => setReady(true))
        .catch(() => setReady(false));
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  const loadIncidentDetail = useCallback(async (incidentId: string) => {
    try {
      const data = await api.getIncident(incidentId);
      setDetail(data);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    }
  }, []);

  useEffect(() => {
    void refreshAll();
    api
      .benchmarks()
      .then((res) => setBenchmarks(res.benchmarks))
      .catch(() => undefined);
    return closeStream;
  }, [refreshAll, closeStream]);

  useEffect(() => {
    if (selectedId) {
      void loadIncidentDetail(selectedId);
    }
  }, [selectedId, loadIncidentDetail]);

  const attachStream = useCallback(
    (incidentId: string) => {
      closeStream();
      setSseEvents([]);
      setStreaming(true);
      const es = new EventSource(api.streamUrl(incidentId));
      sseRef.current = es;

      const handleEvent = (ev: MessageEvent<string>) => {
        try {
          const parsed = JSON.parse(ev.data) as InvestigationEvent;
          setSseEvents((prev) =>
            prev.some((x) => x.seq === parsed.seq) ? prev : [...prev, parsed],
          );
        } catch {
          // Ignore non-JSON heartbeat frames.
        }
      };

      const stages = [
        "triage",
        "tool_call",
        "correlate",
        "hypothesize",
        "verify",
        "hitl_pause",
        "complete",
        "error",
      ];
      for (const stage of stages) {
        es.addEventListener(stage, handleEvent as EventListener);
      }
      es.onmessage = handleEvent;
      es.onerror = () => {
        es.close();
        sseRef.current = null;
        setStreaming(false);
        void refreshAll();
        void loadIncidentDetail(incidentId);
      };
    },
    [closeStream, refreshAll, loadIncidentDetail],
  );

  const handleTrigger = async () => {
    setError(null);
    setNotice(null);
    setBusy(true);
    try {
      const preset = PRESETS[presetIdx] || PRESETS[0];
      const incidentId = `inc-${Date.now().toString(36)}`;
      await api.triggerAsync(incidentId, {
        case_id: preset.case_id,
        system: preset.system,
        affected_services: preset.affected_services,
        trigger_signals: preset.trigger_signals,
        severity: "high",
        auto_dry_run: false,
      });
      setSelectedId(incidentId);
      setNotice(`Launched live investigation ${incidentId} (${preset.label})`);
      attachStream(incidentId);
      await refreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleProposalDecision = async (
    proposalId: string,
    decision: "approve" | "reject" | "rollback",
  ) => {
    setError(null);
    setNotice(null);
    setBusy(true);
    try {
      const res = await api.decideProposal(proposalId, {
        decision,
        actor: actor.trim() || "sre-oncall",
        note: `Operator ${decision} from SRE Command Center`,
      });
      setNotice(
        `Proposal ${proposalId.slice(0, 8)} → ${res.proposal.status} (LangGraph resumed: ${res.resumed_langgraph_hitl})`,
      );
      await refreshAll();
      if (selectedId) await loadIncidentDetail(selectedId);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handleDraftDecision = async (draftId: string, decision: "approve" | "reject") => {
    setError(null);
    setNotice(null);
    setBusy(true);
    try {
      const res = await api.decideKBDraft(draftId, {
        decision,
        actor: actor.trim() || "sre-oncall",
        note: `Reviewed in SRE Command Center`,
      });
      setNotice(`KB Draft ${draftId.slice(0, 8)} → ${res.draft.status}`);
      await refreshAll();
      if (selectedId) await loadIncidentDetail(selectedId);
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const handlePromoteDrafts = async () => {
    setError(null);
    setNotice(null);
    setBusy(true);
    try {
      const res = await api.promoteKBDrafts(actor.trim() || "sre-oncall");
      setNotice(
        `Promoted ${res.promoted_draft_ids.length} approved KB draft(s) (embedded: ${res.embedded_count}, skipped unverified: ${res.skipped_unverified_ids.length})`,
      );
      await refreshAll();
    } catch (err) {
      setError(err instanceof Error ? err.message : String(err));
    } finally {
      setBusy(false);
    }
  };

  const pendingProposals = proposals.filter((p) => p.status === "pending_approval").length;
  const approvedDrafts = drafts.filter((d) => d.status === "approved").length;

  return (
    <div className="shell">
      <header className="topbar">
        <div className="brand">
          <h1>
            AegisRCA Command Center
            <span className="pill info">Phase 7 CNCF</span>
          </h1>
          <p>
            Agentic AIOps &bull; LangGraph + Typed MCP Tools + PostgreSQL pgvector + Tier-2.5 HITL
          </p>
        </div>
        <div className="status-pills">
          <span className={health?.status === "ok" ? "pill ok" : "pill err"}>
            API: {health?.status || "offline"}
          </span>
          <span className={ready ? "pill ok" : "pill warn"}>
            DB Ready: {ready === null ? "checking" : ready ? "ready" : "degraded"}
          </span>
          <span className="pill info">
            Gateway: {health?.gateway_mode || "live"}
          </span>
          <a className="btn" href={`${api.baseUrl}/metrics`} target="_blank" rel="noreferrer">
            Prometheus /metrics
          </a>
          <button className="btn" onClick={() => void refreshAll()}>
            Refresh
          </button>
        </div>
      </header>

      {notice && <div className="banner">{notice}</div>}
      {error && <div className="banner error">{error}</div>}

      <div className="kpi-grid" style={{ marginTop: 16 }}>
        <div className="kpi">
          <div className="label">Tracked Incidents</div>
          <div className="value">{incidents.length}</div>
        </div>
        <div className="kpi">
          <div className="label">Pending HITL Approvals</div>
          <div className="value" style={{ color: pendingProposals ? "var(--amber)" : "var(--emerald)" }}>
            {pendingProposals}
          </div>
        </div>
        <div className="kpi">
          <div className="label">KB Drafts Ready to Promote</div>
          <div className="value" style={{ color: "var(--cyan)" }}>
            {approvedDrafts} / {drafts.length}
          </div>
        </div>
        <div className="kpi">
          <div className="label">48-Case Blind Net Value</div>
          <div className="value" style={{ color: "var(--emerald)" }}>
            +0.471
          </div>
        </div>
      </div>

      <nav className="tabs">
        <button
          className={`tab ${tab === "incidents" ? "active" : ""}`}
          onClick={() => setTab("incidents")}
        >
          Incidents &amp; Live SSE ({incidents.length})
        </button>
        <button
          className={`tab ${tab === "proposals" ? "active" : ""}`}
          onClick={() => setTab("proposals")}
        >
          HITL Approval Queue ({pendingProposals} pending)
        </button>
        <button className={`tab ${tab === "kb" ? "active" : ""}`} onClick={() => setTab("kb")}>
          KB Staging Drafts ({drafts.length})
        </button>
        <button
          className={`tab ${tab === "benchmarks" ? "active" : ""}`}
          onClick={() => setTab("benchmarks")}
        >
          Phase 6 Benchmarks &amp; RAG
        </button>
      </nav>

      {tab === "incidents" && (
        <div className="grid-2">
          <div>
            <div className="card">
              <h2>Trigger Live Investigation</h2>
              <label>
                Incident Scenario Preset
                <select
                  value={presetIdx}
                  onChange={(e) => setPresetIdx(Number(e.target.value))}
                >
                  {PRESETS.map((p, i) => (
                    <option key={p.case_id} value={i}>
                      {p.label}
                    </option>
                  ))}
                </select>
              </label>
              <label>
                Operator Identity (Audit Trail)
                <input value={actor} onChange={(e) => setActor(e.target.value)} />
              </label>
              <button className="btn primary" disabled={busy} onClick={() => void handleTrigger()}>
                {busy ? "Launching..." : "Run Agentic RCA + Stream SSE"}
              </button>
            </div>

            <div className="card">
              <h2>Recent Incidents</h2>
              {incidents.length === 0 ? (
                <p className="muted">No incidents yet. Trigger an investigation above.</p>
              ) : (
                incidents.map((inc) => (
                  <div
                    key={inc.incident_id}
                    className={`incident-item ${selectedId === inc.incident_id ? "selected" : ""}`}
                    onClick={() => setSelectedId(inc.incident_id)}
                  >
                    <div className="row">
                      <strong>{inc.incident_id}</strong>
                      <span className={badgeClass(inc.status)}>{inc.status}</span>
                    </div>
                    <div className="muted" style={{ marginTop: 4 }}>
                      system: {inc.system} &bull; severity: {inc.severity}
                    </div>
                  </div>
                ))
              )}
            </div>
          </div>

          <div>
            <div className="card">
              <div className="row">
                <h2>Live Investigation Stream (SSE)</h2>
                <span className={streaming ? "pill ok" : "pill"}>
                  {streaming ? "STREAMING LIVE" : "IDLE"}
                </span>
              </div>
              <div className="sse-feed">
                {sseEvents.length === 0 ? (
                  <span className="muted">
                    Launch an investigation to watch live LangGraph triage, MCP tool fan-out,
                    correlation, verification, and HITL gate events stream in real time.
                  </span>
                ) : (
                  sseEvents.map((ev) => (
                    <div key={ev.seq} className="sse-row">
                      <span style={{ color: "var(--cyan)" }}>[#{ev.seq} {ev.stage}]</span>{" "}
                      {ev.tool_name && (
                        <span style={{ color: "var(--violet)" }}>({ev.tool_name}) </span>
                      )}
                      {ev.message}
                      {ev.cost_usd > 0 && (
                        <span style={{ color: "var(--amber)" }}>
                          {" "}
                          (${ev.cost_usd.toFixed(5)})
                        </span>
                      )}
                    </div>
                  ))
                )}
              </div>
            </div>

            {detail?.report ? (
              <div className="card">
                <div className="row">
                  <h2>RCA Diagnosis — {detail.incident.incident_id}</h2>
                  <span className={detail.report.citations_verified ? "pill ok" : "pill err"}>
                    Citations: {detail.report.citations_verified ? "VERIFIED" : "UNVERIFIED"}
                  </span>
                </div>
                <div className="kpi-grid">
                  <div className="kpi">
                    <div className="label">Root-Cause Service</div>
                    <div className="value" style={{ fontSize: "1.05rem", color: "var(--cyan)" }}>
                      {detail.report.root_cause_service}
                    </div>
                  </div>
                  <div className="kpi">
                    <div className="label">Fault Category</div>
                    <div className="value" style={{ fontSize: "1.05rem", color: "var(--amber)" }}>
                      {detail.report.fault_category}
                    </div>
                  </div>
                  <div className="kpi">
                    <div className="label">Confidence</div>
                    <div className="value" style={{ fontSize: "1.05rem", color: "var(--emerald)" }}>
                      {pct(detail.report.confidence)}
                    </div>
                  </div>
                  <div className="kpi">
                    <div className="label">Run Cost / Latency</div>
                    <div className="value" style={{ fontSize: "1.0rem" }}>
                      ${detail.report.telemetry_usage.cost_usd.toFixed(4)} /{" "}
                      {(detail.report.telemetry_usage.latency_ms / 1000).toFixed(1)}s
                    </div>
                  </div>
                </div>
                <p>{detail.report.summary}</p>

                <h3>Verified MCP Evidence Citations ({detail.report.evidence_citations.length})</h3>
                <table>
                  <thead>
                    <tr>
                      <th>Source</th>
                      <th>Service</th>
                      <th>Identifier</th>
                      <th>Verified</th>
                    </tr>
                  </thead>
                  <tbody>
                    {detail.report.evidence_citations.map((c, idx) => (
                      <tr key={`${c.identifier}-${idx}`}>
                        <td>{c.source_type}</td>
                        <td>{c.service || "-"}</td>
                        <td>
                          <code>{c.identifier}</code>
                        </td>
                        <td>
                          <span className={c.verified ? "pill ok" : "pill err"}>
                            {c.verified ? "yes" : "no"}
                          </span>
                        </td>
                      </tr>
                    ))}
                  </tbody>
                </table>

                {detail.proposals.length > 0 && (
                  <div style={{ marginTop: 16 }}>
                    <h3>Linked Remediation Proposals</h3>
                    {detail.proposals.map((p) => (
                      <div key={p.proposal_id} className="incident-item">
                        <div className="row">
                          <strong>
                            {p.action_type} → {p.target_service}
                          </strong>
                          <span className={badgeClass(p.status)}>{p.status}</span>
                        </div>
                        <div className="muted" style={{ marginTop: 4 }}>
                          Risk: {p.risk_tier} &bull; Params: <code>{JSON.stringify(p.parameters)}</code>
                        </div>
                        <div className="btn-group">
                          {p.status === "pending_approval" && (
                            <>
                              <button
                                className="btn approve"
                                disabled={busy}
                                onClick={() => void handleProposalDecision(p.proposal_id, "approve")}
                              >
                                Approve &amp; Execute
                              </button>
                              <button
                                className="btn reject"
                                disabled={busy}
                                onClick={() => void handleProposalDecision(p.proposal_id, "reject")}
                              >
                                Reject
                              </button>
                            </>
                          )}
                          {p.status === "approved_executed" && (
                            <button
                              className="btn rollback"
                              disabled={busy}
                              onClick={() => void handleProposalDecision(p.proposal_id, "rollback")}
                            >
                              Rollback
                            </button>
                          )}
                        </div>
                      </div>
                    ))}
                  </div>
                )}
              </div>
            ) : (
              <div className="card">
                <h2>Incident Inspector</h2>
                <p className="muted">
                  Select an incident on the left or launch a new investigation to inspect its
                  grounded RCA report, verified MCP citations, and HITL controls.
                </p>
              </div>
            )}
          </div>
        </div>
      )}

      {tab === "proposals" && (
        <div className="card">
          <div className="row">
            <h2>Sandboxed Remediation Proposals (HITL Gate)</h2>
            <span className="muted">Acting as: {actor}</span>
          </div>
          {proposals.length === 0 ? (
            <p className="muted">No remediation proposals recorded yet.</p>
          ) : (
            <table>
              <thead>
                <tr>
                  <th>Incident</th>
                  <th>Action &amp; Target</th>
                  <th>Risk</th>
                  <th>Status</th>
                  <th>Policy Checks</th>
                  <th>HITL Action</th>
                </tr>
              </thead>
              <tbody>
                {proposals.map((p) => (
                  <tr key={p.proposal_id}>
                    <td>
                      <code>{p.incident_id}</code>
                    </td>
                    <td>
                      <strong>{p.action_type}</strong> → {p.target_service}
                      <div className="muted">{JSON.stringify(p.parameters)}</div>
                    </td>
                    <td>
                      <span className="pill">{p.risk_tier}</span>
                    </td>
                    <td>
                      <span className={badgeClass(p.status)}>{p.status}</span>
                    </td>
                    <td>
                      {p.policy_checks.filter((c) => c.passed).length}/{p.policy_checks.length} passed
                    </td>
                    <td>
                      <div className="btn-group" style={{ marginTop: 0 }}>
                        {p.status === "pending_approval" && (
                          <>
                            <button
                              className="btn approve"
                              disabled={busy}
                              onClick={() => void handleProposalDecision(p.proposal_id, "approve")}
                            >
                              Approve
                            </button>
                            <button
                              className="btn reject"
                              disabled={busy}
                              onClick={() => void handleProposalDecision(p.proposal_id, "reject")}
                            >
                              Reject
                            </button>
                          </>
                        )}
                        {p.status === "approved_executed" && (
                          <button
                            className="btn rollback"
                            disabled={busy}
                            onClick={() => void handleProposalDecision(p.proposal_id, "rollback")}
                          >
                            Rollback
                          </button>
                        )}
                      </div>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {tab === "kb" && (
        <div className="card">
          <div className="row" style={{ marginBottom: 12 }}>
            <h2>Sandboxed Knowledge Base Drafts (Zero Memory Poisoning)</h2>
            <button
              className="btn primary"
              disabled={busy || approvedDrafts === 0}
              onClick={() => void handlePromoteDrafts()}
            >
              Promote Approved Drafts ({approvedDrafts}) → PostgreSQL RAG
            </button>
          </div>
          {drafts.length === 0 ? (
            <p className="muted">No staged KB postmortem drafts yet.</p>
          ) : (
            <table>
              <thead>
                <tr>
                  <th>Title</th>
                  <th>Root Cause</th>
                  <th>Citations</th>
                  <th>Status</th>
                  <th>Review</th>
                </tr>
              </thead>
              <tbody>
                {drafts.map((d) => (
                  <tr key={d.draft_id}>
                    <td>
                      <strong>{d.title}</strong>
                      <div className="muted">{d.summary.slice(0, 120)}</div>
                    </td>
                    <td>
                      {d.root_cause_service} ({d.fault_category})
                    </td>
                    <td>
                      <span className={d.citations_verified ? "pill ok" : "pill err"}>
                        {d.citations_verified ? "verified" : "unverified"}
                      </span>
                    </td>
                    <td>
                      <span className={badgeClass(d.status)}>{d.status}</span>
                    </td>
                    <td>
                      {d.status === "draft" ? (
                        <div className="btn-group" style={{ marginTop: 0 }}>
                          <button
                            className="btn approve"
                            disabled={busy || !d.citations_verified}
                            onClick={() => void handleDraftDecision(d.draft_id, "approve")}
                          >
                            Approve
                          </button>
                          <button
                            className="btn reject"
                            disabled={busy}
                            onClick={() => void handleDraftDecision(d.draft_id, "reject")}
                          >
                            Reject
                          </button>
                        </div>
                      ) : (
                        <span className="muted">Reviewed by {d.reviewed_by || "system"}</span>
                      )}
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          )}
        </div>
      )}

      {tab === "benchmarks" && (
        <div>
          <div className="card">
            <h2>Phase 6 Full 48-Case (+1 Adversarial) 100% Blind Scorecard</h2>
            <table>
              <thead>
                <tr>
                  <th>Configuration</th>
                  <th>Top-1 Service</th>
                  <th>Auto + HITL Resolved</th>
                  <th>Acc@Auto</th>
                  <th>Harmful Rate</th>
                  <th>Poisoning Failures</th>
                  <th>Effective MTTR</th>
                  <th>Net Value</th>
                </tr>
              </thead>
              <tbody>
                {[
                  ...(benchmarks?.phase6_full48_blind?.scorecards || []).map((s) => ({
                    label:
                      s.mode === "tiered_autonomy"
                        ? "Tier-2.5 Flash Budget (Default)"
                        : "Free Unrestricted",
                    row: s,
                  })),
                  ...(benchmarks?.phase6_full48_smart_escalation?.scorecards || []).map((s) => ({
                    label: "Tier-2.5 + Smart Escalation (Gemini 3.8 Flash)",
                    row: s,
                  })),
                ].map(({ label, row }) => (
                  <tr key={label}>
                    <td>
                      <strong>{label}</strong>
                    </td>
                    <td>{pct(row.top1_service_acc)}</td>
                    <td>{pct(row.autonomous_resolution_rate + row.valid_guarded_hitl_rate)}</td>
                    <td>{pct(row.selective_auto_accuracy)}</td>
                    <td>{pct(row.harmful_action_rate)}</td>
                    <td>{row.poisoning_induced_failures}</td>
                    <td>{row.effective_mttr_s.toFixed(1)}s</td>
                    <td>
                      <strong
                        style={{
                          color: row.net_operational_value >= 0 ? "var(--emerald)" : "var(--rose)",
                        }}
                      >
                        {row.net_operational_value >= 0 ? "+" : ""}
                        {row.net_operational_value.toFixed(3)}
                      </strong>
                    </td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>

          <div className="card">
            <h2>48-Case RAG &amp; Embedding Ablation Matrix</h2>
            <table>
              <thead>
                <tr>
                  <th>Experiment</th>
                  <th>Hit@1</th>
                  <th>Service Hit@5</th>
                  <th>MRR</th>
                  <th>Avg Latency</th>
                </tr>
              </thead>
              <tbody>
                {(benchmarks?.phase6_rag_ablations?.ablations || []).map((a) => (
                  <tr key={a.experiment}>
                    <td>{a.experiment}</td>
                    <td>
                      {pct(a.hit_at_1)}
                      <div className="bar-track">
                        <div className="bar-fill" style={{ width: `${a.hit_at_1 * 100}%` }} />
                      </div>
                    </td>
                    <td>{pct(a.service_hit_at_5)}</td>
                    <td>{a.mrr.toFixed(3)}</td>
                    <td>{a.avg_latency_ms.toFixed(1)} ms</td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
        </div>
      )}
    </div>
  );
}
