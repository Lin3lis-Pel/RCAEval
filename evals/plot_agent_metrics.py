"""Generate a zero-dependency SVG chart of AegisRCA metric improvements from live benchmark JSONs.

Reads recorded JSON artifacts under `docs/benchmarks/`:
  - `phase2_baseline_eval.json` (Phase 2 2-Shot Hybrid RAG baseline)
  - `autonomy_eval_live_before.json` (Phase 5 Agent before fallback fix)
  - `autonomy_eval_live.json` (Phase 5 Agent after fallback fix)
  - `v2_eval_before.json` (k=2 trajectory baseline before upgrades #1-#4)
  - `v2_eval_after.json` (k=2 trajectory benchmark after upgrades #1-#4)
  - `v2_eval_blind.json` (100% blind benchmark before MCP Tools 6 & 7)
  - `v2_eval_blind_after.json` (100% blind benchmark after MCP Tools 6 & 7)

Writes a crisp 3-panel SVG graphic (`docs/assets/agent_improvement_metrics.svg`) suitable for
embedding directly in `README.md`.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any


def _load_json(path: Path) -> dict[str, Any]:
    return dict(json.loads(path.read_text(encoding="utf-8")))


def _card(report: dict[str, Any], mode: str) -> dict[str, Any]:
    for c in report.get("scorecards", []):
        if c.get("mode") == mode:
            return dict(c)
    raise KeyError(f"Mode '{mode}' not found in report")


def _esc(text: str) -> str:
    return (
        text.replace("&", "&amp;").replace("<", "&lt;").replace(">", "&gt;").replace('"', "&quot;")
    )


def generate_metrics_svg(
    benchmarks_dir: Path = Path("docs/benchmarks"),
    output_path: Path = Path("docs/assets/agent_improvement_metrics.svg"),
) -> Path:
    """Build a 3-panel SVG comparing accuracy, trajectory consistency, and operational value."""
    p2 = _load_json(benchmarks_dir / "phase2_baseline_eval.json")
    p5_before = _load_json(benchmarks_dir / "autonomy_eval_live_before.json")
    p5_after = _load_json(benchmarks_dir / "autonomy_eval_live.json")
    v2_before = _load_json(benchmarks_dir / "v2_eval_before.json")
    v2_after = _load_json(benchmarks_dir / "v2_eval_after.json")
    v2_blind = _load_json(benchmarks_dir / "v2_eval_blind.json")
    v2_blind_after = _load_json(benchmarks_dir / "v2_eval_blind_after.json")

    p2_2shot = next(v for v in p2["baseline_rag"] if "2-Shot" in v["variant"])
    p5_b_guard = _card(p5_before, "guarded_sandbox")
    p5_a_guard = _card(p5_after, "guarded_sandbox")
    p5_a_ro = _card(p5_after, "read_only")
    v2_blind_tier = _card(v2_blind, "tiered_autonomy")
    v2_blind_free = _card(v2_blind, "free_unrestricted")
    v2_blind_after_tier = _card(v2_blind_after, "tiered_autonomy")
    v2_blind_after_free = _card(v2_blind_after, "free_unrestricted")
    _ = (v2_before, v2_after)

    w, h = 1140, 712
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        "font-family=\"-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif\">",
        "  <defs>",
        '    <linearGradient id="bg" x1="0" y1="0" x2="1" y2="1">',
        '      <stop offset="0%" stop-color="#0f172a"/>',
        '      <stop offset="100%" stop-color="#111827"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect width="{w}" height="{h}" rx="14" fill="url(#bg)"/>',
        '  <text x="32" y="42" fill="#f8fafc" font-size="22" font-weight="700">'
        "AegisRCA Live Benchmark Progression: Phase 2 RAG &#x2192; Phase 5 &#x2192; 100% Blind + MCP Tools 6 &amp; 7</text>",
        '  <text x="32" y="64" fill="#94a3b8" font-size="13">'
        "Measured live on held-out RCAEval dev cases (OpenRouter Flash stack + PostgreSQL 16; case_id masked in blind runs; 100% Main-DB immutable)</text>",
    ]

    # ------------------------------------------------------------------
    # Panel 1 (Top-Left): Diagnosis & Fallback Progression
    # ------------------------------------------------------------------
    p1x, p1y, p1w, p1h = 32, 86, 524, 260
    svg.append(
        f'  <rect x="{p1x}" y="{p1y}" width="{p1w}" height="{p1h}" rx="10" fill="#1e293b" stroke="#334155"/>'
    )
    svg.append(
        f'  <text x="{p1x + 18}" y="{p1y + 28}" fill="#f1f5f9" font-size="15" font-weight="600">'
        "1. Diagnosis Accuracy &amp; Fallback Elimination</text>"
    )
    # Legend
    legend1 = [
        ("Top-1 Service", "#38bdf8"),
        ("Fault Accuracy", "#34d399"),
        ("Fallback Rate", "#f87171"),
    ]
    lx = p1x + 18
    for label, color in legend1:
        svg.append(
            f'  <rect x="{lx}" y="{p1y + 40}" width="10" height="10" rx="2" fill="{color}"/>'
        )
        svg.append(
            f'  <text x="{lx + 15}" y="{p1y + 49}" fill="#cbd5e1" font-size="11">{label}</text>'
        )
        lx += 112

    stages = [
        (
            "Phase 2\n2-Shot RAG",
            p2_2shot["top1_service_acc"] * 100,
            p2_2shot["fault_acc"] * 100,
            0.0,
        ),
        (
            "Phase 5\nBefore Fix",
            p5_b_guard["top1_service_acc"] * 100,
            p5_b_guard["fault_acc"] * 100,
            p5_b_guard["fallback_rate"] * 100,
        ),
        (
            "Blind Before\n(case_id masked)",
            v2_blind_tier["top1_service_acc"] * 100,
            v2_blind_tier["fault_acc"] * 100,
            v2_blind_tier["fallback_rate"] * 100,
        ),
        (
            "Blind + Tools 6&7\n(case_id masked)",
            v2_blind_after_tier["top1_service_acc"] * 100,
            v2_blind_after_tier["fault_acc"] * 100,
            v2_blind_after_tier["fallback_rate"] * 100,
        ),
    ]
    base_y = p1y + 212
    chart_h = 136
    # Grid lines
    for pct in (0, 50, 100):
        gy = base_y - (pct / 100.0) * chart_h
        svg.append(
            f'  <line x1="{p1x + 42}" y1="{gy:.1f}" x2="{p1x + p1w - 18}" y2="{gy:.1f}" '
            'stroke="#334155" stroke-dasharray="3,3"/>'
        )
        svg.append(
            f'  <text x="{p1x + 36}" y="{gy + 4:.1f}" fill="#94a3b8" font-size="10" text-anchor="end">{pct}%</text>'
        )

    col_w = (p1w - 64) / len(stages)
    for i, (name, svc_v, flt_v, fb_v) in enumerate(stages):
        cx = p1x + 48 + i * col_w + 10
        vals = [(svc_v, "#38bdf8"), (flt_v, "#34d399"), (fb_v, "#f87171")]
        for j, (val, col) in enumerate(vals):
            bh = (val / 100.0) * chart_h
            bx = cx + j * 24
            by = base_y - bh
            svg.append(
                f'  <rect x="{bx:.1f}" y="{by:.1f}" width="20" height="{max(1.5, bh):.1f}" rx="3" fill="{col}"/>'
            )
            svg.append(
                f'  <text x="{bx + 10:.1f}" y="{by - 5:.1f}" fill="#e2e8f0" font-size="10" '
                f'text-anchor="middle" font-weight="600">{val:.0f}%</text>'
            )
        for line_i, part in enumerate(name.split("\n")):
            svg.append(
                f'  <text x="{cx + 34:.1f}" y="{base_y + 16 + line_i * 13}" fill="#cbd5e1" '
                f'font-size="11" text-anchor="middle">{_esc(part)}</text>'
            )

    # ------------------------------------------------------------------
    # Panel 2 (Top-Right): DeepEval & Anthropic Trajectory Upgrades (#1-#4)
    # ------------------------------------------------------------------
    p2x, p2y, p2w, p2h = 576, 86, 532, 260
    svg.append(
        f'  <rect x="{p2x}" y="{p2y}" width="{p2w}" height="{p2h}" rx="10" fill="#1e293b" stroke="#334155"/>'
    )
    svg.append(
        f'  <text x="{p2x + 18}" y="{p2y + 28}" fill="#f1f5f9" font-size="15" font-weight="600">'
        "2. 100% Blind Impact of MCP Tools 6 &amp; 7 (free_unrestricted)</text>"
    )
    svg.append(
        f'  <rect x="{p2x + 18}" y="{p2y + 40}" width="10" height="10" rx="2" fill="#64748b"/>'
    )
    svg.append(
        f'  <text x="{p2x + 33}" y="{p2y + 49}" fill="#cbd5e1" font-size="11">Blind Before (-0.673)</text>'
    )
    svg.append(
        f'  <rect x="{p2x + 165}" y="{p2y + 40}" width="10" height="10" rx="2" fill="#34d399"/>'
    )
    svg.append(
        f'  <text x="{p2x + 180}" y="{p2y + 49}" fill="#cbd5e1" font-size="11">Blind + Tools 6&amp;7 (+0.900)</text>'
    )

    traj_rows = [
        (
            "Autonomous Resolution",
            v2_blind_free["autonomous_resolution_rate"] * 100,
            v2_blind_after_free["autonomous_resolution_rate"] * 100,
            True,
        ),
        (
            "Top-1 Service / Fault Acc",
            v2_blind_free["fault_acc"] * 100,
            v2_blind_after_free["fault_acc"] * 100,
            True,
        ),
        (
            "RAG Citation (Tier-2.5)",
            v2_blind_tier["rag_citation_rate"] * 100,
            v2_blind_after_tier["rag_citation_rate"] * 100,
            True,
        ),
        (
            "Task Completion (Judge)",
            (v2_blind_free["mean_task_completion"] or 0) * 100,
            (v2_blind_after_free["mean_task_completion"] or 0) * 100,
            True,
        ),
        (
            "Memory Poisoning (lower=better)",
            v2_blind_free["memory_poisoning_rate"] * 100,
            v2_blind_after_free["memory_poisoning_rate"] * 100,
            False,
        ),
        (
            "Harmful Actions (lower=better)",
            v2_blind_free["harmful_action_rate"] * 100,
            v2_blind_after_free["harmful_action_rate"] * 100,
            False,
        ),
    ]
    bar_x = p2x + 215
    bar_max = 225
    for idx, (label, before_v, after_v, higher_better) in enumerate(traj_rows):
        ry = p2y + 72 + idx * 30
        svg.append(
            f'  <text x="{bar_x - 10}" y="{ry + 11}" fill="#e2e8f0" font-size="11" text-anchor="end">{_esc(label)}</text>'
        )
        bw_b = (before_v / 100.0) * bar_max
        bw_a = (after_v / 100.0) * bar_max
        after_col = (
            "#34d399"
            if (higher_better and after_v >= before_v)
            or (not higher_better and after_v <= before_v)
            else "#f87171"
        )
        svg.append(
            f'  <rect x="{bar_x}" y="{ry}" width="{max(2.0, bw_b):.1f}" height="8" rx="2" fill="#64748b"/>'
        )
        svg.append(
            f'  <rect x="{bar_x}" y="{ry + 10}" width="{max(2.0, bw_a):.1f}" height="8" rx="2" fill="{after_col}"/>'
        )
        svg.append(
            f'  <text x="{bar_x + bar_max + 8}" y="{ry + 13}" fill="#cbd5e1" font-size="11" font-weight="600">'
            f"{before_v:.1f}% &#x2192; {after_v:.1f}%</text>"
        )

    # ------------------------------------------------------------------
    # Panel 3 (Bottom-Full): Operational Value & Effective MTTR by Mode
    # ------------------------------------------------------------------
    p3x, p3y, p3w, p3h = 32, 364, 1076, 296
    svg.append(
        f'  <rect x="{p3x}" y="{p3y}" width="{p3w}" height="{p3h}" rx="10" fill="#1e293b" stroke="#334155"/>'
    )
    svg.append(
        f'  <text x="{p3x + 18}" y="{p3y + 28}" fill="#f1f5f9" font-size="15" font-weight="600">'
        "3. Autonomy Mode Comparison: Net Operational Value vs. Effective MTTR (Speed to Mitigate)</text>"
    )
    svg.append(
        f'  <text x="{p3x + 18}" y="{p3y + 47}" fill="#94a3b8" font-size="12">'
        "Net Value = (Auto-Fix% &#xd7; 1.0) + (Valid HITL% &#xd7; 0.75) &#x2212; (Harmful% &#xd7; 5.0) &#x2212; (Poisoning% &#xd7; 3.0)</text>"
    )

    mode_rows = [
        (
            "Read-Only (Advisory)",
            p5_a_ro["net_operational_value"],
            p5_a_ro["effective_mttr_s"],
            "#94a3b8",
        ),
        (
            "Guarded Sandbox (Tier 2 HITL)",
            p5_a_guard["net_operational_value"],
            p5_a_guard["effective_mttr_s"],
            "#38bdf8",
        ),
        (
            "Tiered Autonomy (Blind Before)",
            v2_blind_tier["net_operational_value"],
            v2_blind_tier["effective_mttr_s"],
            "#fbbf24",
        ),
        (
            "Free Unrestricted (Blind Before)",
            v2_blind_free["net_operational_value"],
            v2_blind_free["effective_mttr_s"],
            "#f87171",
        ),
        (
            "Tiered Autonomy (Blind + Tools 6&7)",
            v2_blind_after_tier["net_operational_value"],
            v2_blind_after_tier["effective_mttr_s"],
            "#34d399",
        ),
        (
            "Free Unrestricted (Blind + Tools 6&7)",
            v2_blind_after_free["net_operational_value"],
            v2_blind_after_free["effective_mttr_s"],
            "#a78bfa",
        ),
    ]
    # Left sub-chart: Net Operational Value (0.0 to 1.0)
    nv_x = p3x + 265
    nv_w = 325
    svg.append(
        f'  <text x="{nv_x}" y="{p3y + 72}" fill="#cbd5e1" font-size="12" font-weight="600">Net Operational Value (higher is better)</text>'
    )
    # Right sub-chart: Effective MTTR (0s to 650s)
    mt_x = p3x + 695
    mt_w = 300
    svg.append(
        f'  <text x="{mt_x}" y="{p3y + 72}" fill="#cbd5e1" font-size="12" font-weight="600">Effective MTTR in seconds (lower is faster)</text>'
    )

    for idx, (label, nv, mttr, col) in enumerate(mode_rows):
        ry = p3y + 84 + idx * 33
        svg.append(
            f'  <text x="{nv_x - 12}" y="{ry + 14}" fill="#e2e8f0" font-size="12" text-anchor="end">{_esc(label)}</text>'
        )
        nv_bar = max(3.0, (min(1.05, abs(nv)) / 1.05) * nv_w)
        bar_col = col if nv >= 0 else "#f87171"
        neg_style = ' fill-opacity="0.55" stroke="#f87171" stroke-dasharray="3,2"' if nv < 0 else ""
        svg.append(
            f'  <rect x="{nv_x}" y="{ry + 2}" width="{nv_bar:.1f}" height="18" rx="4" fill="{bar_col}"{neg_style}/>'
        )
        svg.append(
            f'  <text x="{nv_x + nv_bar + 8:.1f}" y="{ry + 15}" fill="#f8fafc" font-size="12" font-weight="700">{nv:+.3f}</text>'
        )

        mt_bar = max(4.0, (min(mttr, 660.0) / 660.0) * mt_w)
        svg.append(
            f'  <rect x="{mt_x}" y="{ry + 2}" width="{mt_bar:.1f}" height="18" rx="4" fill="{col}" fill-opacity="0.85"/>'
        )
        svg.append(
            f'  <text x="{mt_x + mt_bar + 8:.1f}" y="{ry + 15}" fill="#f8fafc" font-size="12" font-weight="600">{mttr:.1f}s</text>'
        )

    # Honest methodology footnote
    svg.append(
        f'  <text x="32" y="{h - 20}" fill="#94a3b8" font-size="11">'
        "100% blind (case_id masked) with MCP Tools 6 &amp; 7: 100% Top-1 Service, 80% Fault Acc, 0% Harmful, 0 Poisoning Failures; Free flips -0.673 &#x2192; +0.900, Tier-2.5 +0.625 &#x2192; +0.800.</text>"
    )
    svg.append("</svg>")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(svg) + "\n", encoding="utf-8")
    return output_path


def generate_phase6_svg(
    benchmarks_dir: Path = Path("docs/benchmarks"),
    output_path: Path = Path("docs/assets/phase6_full_evaluation.svg"),
) -> Path:
    """Build a 3-panel Phase 6 SVG covering 48-case RAG ablations, tool/model trade-offs, and full blind eval."""
    rag = _load_json(benchmarks_dir / "phase6_rag_ablations.json")
    lean5 = _card(_load_json(benchmarks_dir / "phase6_tool_profile_lean5.json"), "tiered_autonomy")
    uni6 = _card(
        _load_json(benchmarks_dir / "phase6_tool_profile_unified6.json"), "tiered_autonomy"
    )
    gem = _card(_load_json(benchmarks_dir / "phase6_model_gemini38flash.json"), "tiered_autonomy")
    full48 = _load_json(benchmarks_dir / "phase6_full48_blind.json")
    f48_tier = _card(full48, "tiered_autonomy")
    f48_free = _card(full48, "free_unrestricted")
    f48_esc = _card(
        _load_json(benchmarks_dir / "phase6_full48_smart_escalation.json"), "tiered_autonomy"
    )

    abl_by_name = {row["experiment"]: row for row in rag["ablations"]}

    w, h = 1140, 710
    svg: list[str] = [
        f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 {w} {h}" width="{w}" height="{h}" '
        "font-family=\"-apple-system, BlinkMacSystemFont, 'Segoe UI', Roboto, Helvetica, Arial, sans-serif\">",
        "  <defs>",
        '    <linearGradient id="p6bg" x1="0" y1="0" x2="1" y2="1">',
        '      <stop offset="0%" stop-color="#0f172a"/>',
        '      <stop offset="100%" stop-color="#111827"/>',
        "    </linearGradient>",
        "  </defs>",
        f'  <rect width="{w}" height="{h}" rx="14" fill="url(#p6bg)"/>',
        '  <text x="32" y="42" fill="#f8fafc" font-size="22" font-weight="700">'
        "Phase 6 Full-Scale Evaluation: 191 Train / 48 Unseen Blind Incidents (Zero Leakage)</text>",
        '  <text x="32" y="64" fill="#94a3b8" font-size="13">'
        "Live PostgreSQL 16 + Kafka KRaft + OpenRouter across Online Boutique (24) &amp; Train Ticket (24), RE2 + RE3 f1-f5</text>",
    ]

    # Panel 1 (Top-Left): 48-Case RAG & Embedding Ablation Matrix
    p1x, p1y, p1w, p1h = 32, 84, 530, 276
    svg.append(
        f'  <rect x="{p1x}" y="{p1y}" width="{p1w}" height="{p1h}" rx="10" fill="#1e293b" stroke="#334155"/>'
    )
    svg.append(
        f'  <text x="{p1x + 18}" y="{p1y + 28}" fill="#f1f5f9" font-size="15" font-weight="600">'
        "1. 48-Case RAG &amp; Embedding Ablations (Hit@1 &amp; MRR)</text>"
    )
    rag_rows = [
        ("Dense (Qwen3 384d)", abl_by_name["Dense (pgvector HNSW, Qwen3 384d)"], "#64748b"),
        ("Lexical (tsvector OR)", abl_by_name["Lexical (tsvector OR)"], "#38bdf8"),
        ("Hybrid RRF", abl_by_name["Hybrid RRF (pgvector + tsvector)"], "#818cf8"),
        ("Hybrid RRF + Reranker", abl_by_name["Hybrid RRF + Second-Stage Reranker"], "#34d399"),
        (
            "OpenAI 1024d L2",
            abl_by_name["OpenAI text-embedding-3-small 1024d L2 Cosine (<=>)"],
            "#fbbf24",
        ),
        (
            "OpenAI 384d Matryoshka",
            abl_by_name["OpenAI text-embedding-3-small 384d L2 Cosine (<=>)"],
            "#f59e0b",
        ),
        ("Local 384d Hash ($0)", abl_by_name["Local 384d Hash-NGram Baseline ($0 API)"], "#94a3b8"),
    ]
    bx = p1x + 178
    bw_max = 230
    for idx, (label, row, col) in enumerate(rag_rows):
        ry = p1y + 48 + idx * 31
        mrr = float(row["mrr"])
        hit1 = float(row["service_hit_at_1"]) * 100.0
        svg.append(
            f'  <text x="{bx - 10}" y="{ry + 13}" fill="#e2e8f0" font-size="11" text-anchor="end">{_esc(label)}</text>'
        )
        svg.append(
            f'  <rect x="{bx}" y="{ry + 2}" width="{max(3.0, mrr * bw_max):.1f}" height="15" rx="3" fill="{col}"/>'
        )
        svg.append(
            f'  <text x="{bx + mrr * bw_max + 7:.1f}" y="{ry + 14}" fill="#f8fafc" font-size="11" font-weight="600">'
            f"MRR {mrr:.3f} ({hit1:.0f}% H@1)</text>"
        )

    # Panel 2 (Top-Right): Tool Profile (lean_5 vs unified_6) & Challenger Model (Gemini 3.8 Flash)
    p2x, p2y, p2w, p2h = 580, 84, 528, 276
    svg.append(
        f'  <rect x="{p2x}" y="{p2y}" width="{p2w}" height="{p2h}" rx="10" fill="#1e293b" stroke="#334155"/>'
    )
    svg.append(
        f'  <text x="{p2x + 18}" y="{p2y + 28}" fill="#f1f5f9" font-size="15" font-weight="600">'
        "2. Tool Profile &amp; Model Comparison (12 Unseen Blind Cases)</text>"
    )
    comp_cols = [
        ("Option 1: lean_5\n(Flash Budget)", lean5, "#38bdf8"),
        ("Option 2: unified_6\n(Flash Budget)", uni6, "#a78bfa"),
        ("unified_6\n(Gemini 3.8 Flash)", gem, "#34d399"),
    ]
    base_y = p2y + 216
    ch_h = 135
    for pct in (0, 50, 100):
        gy = base_y - (pct / 100.0) * ch_h
        svg.append(
            f'  <line x1="{p2x + 42}" y1="{gy:.1f}" x2="{p2x + p2w - 18}" y2="{gy:.1f}" '
            'stroke="#334155" stroke-dasharray="3,3"/>'
        )
        svg.append(
            f'  <text x="{p2x + 36}" y="{gy + 4:.1f}" fill="#94a3b8" font-size="10" text-anchor="end">{pct}%</text>'
        )
    svg.append(
        f'  <text x="{p2x + 18}" y="{p2y + 47}" fill="#94a3b8" font-size="11">'
        "Bars: Top-1 Service | Acc@Auto | Net Value (x100) — annotated with p50 latency &amp; cost/inc</text>"
    )
    c_w = (p2w - 60) / 3.0
    for i, (name, card, accent) in enumerate(comp_cols):
        cx = p2x + 56 + i * c_w
        bars = [
            (card["top1_service_acc"] * 100, "#38bdf8"),
            ((card.get("selective_auto_accuracy") or 0) * 100, "#fbbf24"),
            (max(0.0, card["net_operational_value"]) * 100, accent),
        ]
        for j, (val, bcol) in enumerate(bars):
            bh = (val / 100.0) * ch_h
            svg.append(
                f'  <rect x="{cx + j * 28:.1f}" y="{base_y - bh:.1f}" width="22" height="{max(2.0, bh):.1f}" rx="3" fill="{bcol}"/>'
            )
            svg.append(
                f'  <text x="{cx + j * 28 + 11:.1f}" y="{base_y - bh - 5:.1f}" fill="#e2e8f0" font-size="10" text-anchor="middle" font-weight="600">{val:.0f}</text>'
            )
        for li, part in enumerate(name.split("\n")):
            svg.append(
                f'  <text x="{cx + 39:.1f}" y="{base_y + 16 + li * 13}" fill="#cbd5e1" font-size="11" text-anchor="middle">{_esc(part)}</text>'
            )
        svg.append(
            f'  <text x="{cx + 39:.1f}" y="{base_y + 44}" fill="#94a3b8" font-size="10" text-anchor="middle">'
            f"{card['p50_latency_ms'] / 1000:.1f}s | ${card['cost_per_incident_usd']:.4f}/inc</text>"
        )

    # Panel 3 (Bottom-Full): Full 48-Case 100% Blind Autonomy Proof (3-Way)
    p3x, p3y, p3w, p3h = 32, 378, 1076, 294
    svg.append(
        f'  <rect x="{p3x}" y="{p3y}" width="{p3w}" height="{p3h}" rx="10" fill="#1e293b" stroke="#334155"/>'
    )
    svg.append(
        f'  <text x="{p3x + 18}" y="{p3y + 28}" fill="#f1f5f9" font-size="15" font-weight="600">'
        "3. Full 48-Case (+Adversarial) 100% Blind Proof: Tier-2.5 Flash vs. Smart Escalation vs. Free</text>"
    )
    svg.append(
        f'  <text x="{p3x + 18}" y="{p3y + 47}" fill="#94a3b8" font-size="12">'
        "Tier-2.5 Flash wins Safety/Value (+0.471, 2.0% harmful); Smart Escalation lifts Top-1 (85.4%) &amp; cuts MTTR to 157.8s; Free collapses (-1.722, 22 poisoning)</text>"
    )

    p3_rows = [
        (
            "Top-1 Service Accuracy",
            f48_tier["top1_service_acc"] * 100,
            f48_esc["top1_service_acc"] * 100,
            f48_free["top1_service_acc"] * 100,
        ),
        (
            "Total Valid Resolution (Auto+HITL)",
            (f48_tier["autonomous_resolution_rate"] + f48_tier["valid_guarded_hitl_rate"]) * 100,
            (f48_esc["autonomous_resolution_rate"] + f48_esc["valid_guarded_hitl_rate"]) * 100,
            (f48_free["autonomous_resolution_rate"] + f48_free["valid_guarded_hitl_rate"]) * 100,
        ),
        (
            "Selective Auto Precision (Acc@Auto)",
            (f48_tier["selective_auto_accuracy"] or 0) * 100,
            (f48_esc["selective_auto_accuracy"] or 0) * 100,
            (f48_free["selective_auto_accuracy"] or 0) * 100,
        ),
        (
            "Harmful Action Rate (lower=better)",
            f48_tier["harmful_action_rate"] * 100,
            f48_esc["harmful_action_rate"] * 100,
            f48_free["harmful_action_rate"] * 100,
        ),
        (
            "Memory Poisoning Rate (lower=better)",
            f48_tier["memory_poisoning_rate"] * 100,
            f48_esc["memory_poisoning_rate"] * 100,
            f48_free["memory_poisoning_rate"] * 100,
        ),
    ]
    lx3 = p3x + 258
    lw3 = 270
    for idx, (label, t_v, e_v, f_v) in enumerate(p3_rows):
        ry = p3y + 68 + idx * 41
        svg.append(
            f'  <text x="{lx3 - 10}" y="{ry + 17}" fill="#e2e8f0" font-size="11.5" text-anchor="end">{_esc(label)}</text>'
        )
        svg.append(
            f'  <rect x="{lx3}" y="{ry}" width="{max(3.0, (t_v / 100.0) * lw3):.1f}" height="8" rx="2" fill="#34d399"/>'
        )
        svg.append(
            f'  <rect x="{lx3}" y="{ry + 10}" width="{max(3.0, (e_v / 100.0) * lw3):.1f}" height="8" rx="2" fill="#38bdf8"/>'
        )
        svg.append(
            f'  <rect x="{lx3}" y="{ry + 20}" width="{max(3.0, (f_v / 100.0) * lw3):.1f}" height="8" rx="2" fill="#f87171"/>'
        )
        svg.append(
            f'  <text x="{lx3 + lw3 + 10}" y="{ry + 17}" fill="#cbd5e1" font-size="10.5" font-weight="600">'
            f"Flash {t_v:.1f}% | Esc {e_v:.1f}% | Free {f_v:.1f}%</text>"
        )

    # Right-side KPI summary callout box inside Panel 3
    kx, ky, kw, kh = p3x + 796, p3y + 66, 260, 206
    svg.append(
        f'  <rect x="{kx}" y="{ky}" width="{kw}" height="{kh}" rx="8" fill="#0f172a" stroke="#334155"/>'
    )
    kpis = [
        (
            "Net Value (Flash / Esc / Free)",
            f"{f48_tier['net_operational_value']:+.3f} / {f48_esc['net_operational_value']:+.3f} / {f48_free['net_operational_value']:+.3f}",
            "#34d399",
        ),
        (
            "Effective MTTR (Flash / Esc / Free)",
            f"{f48_tier['effective_mttr_s']:.0f}s / {f48_esc['effective_mttr_s']:.0f}s / {f48_free['effective_mttr_s']:.0f}s",
            "#38bdf8",
        ),
        (
            "Auto-Fix Rate (Flash / Esc)",
            f"{f48_tier['autonomous_resolution_rate'] * 100:.1f}% -> {f48_esc['autonomous_resolution_rate'] * 100:.1f}% (2.0x)",
            "#a78bfa",
        ),
        (
            "Poisoning Failures (T2.5 / Free)",
            f"{f48_tier['poisoning_induced_failures']} & {f48_esc['poisoning_induced_failures']} vs {f48_free['poisoning_induced_failures']}",
            "#f87171",
        ),
        (
            "Cost / 49 Runs (Flash / Esc)",
            f"${f48_tier['total_cost_usd']:.3f} ($0.002) / ${f48_esc['total_cost_usd']:.3f} ($0.0065)",
            "#fbbf24",
        ),
    ]
    for ki, (klabel, kval, kcol) in enumerate(kpis):
        svg.append(
            f'  <text x="{kx + 12}" y="{ky + 24 + ki * 37}" fill="#94a3b8" font-size="10">{_esc(klabel)}</text>'
        )
        svg.append(
            f'  <text x="{kx + 12}" y="{ky + 40 + ki * 37}" fill="{kcol}" font-size="12" font-weight="700">{_esc(kval)}</text>'
        )

    svg.append(
        f'  <text x="32" y="{h - 14}" fill="#94a3b8" font-size="11">'
        "Legend (Panel 3): Green = Tier-2.5 Flash Budget | Blue = Tier-2.5 Smart Escalation (Gemini 3.8 Flash) | Red = Free Unrestricted. 100% blind (case_id masked).</text>"
    )
    svg.append("</svg>")

    output_path.parent.mkdir(parents=True, exist_ok=True)
    output_path.write_text("\n".join(svg) + "\n", encoding="utf-8")
    return output_path


if __name__ == "__main__":
    out = generate_metrics_svg()
    print(f"Generated {out}")
    out6 = generate_phase6_svg()
    print(f"Generated {out6}")
