"""Baseline retrieval (Dense/Lexical/Hybrid) and 0-shot vs 2-shot RAG evaluation with LLM judge.

Runs strictly read-only on the held-out 20% `test_cases` from `split_manifest.json` so we have an
objective pre-Agentic baseline before introducing Kafka live replay (Phase 3) and LangGraph (Phase 5).
"""

from __future__ import annotations

import json
import re
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
import psycopg
import structlog

from packages.common.config import get_settings
from packages.common.logging import configure_logging
from packages.gateway.client import GatewayConfig, ModelTier, OpenRouterGateway
from packages.rag.embedder import OpenRouterEmbedder
from packages.rag.log_miner import mine_log_templates
from packages.rag.retriever import HybridRetriever, RetrievalMode, SearchHit
from services.pipeline.baselines import BaselineKey, ServiceBaseline, parse_metric_column
from services.pipeline.splitter import load_manifest

logger = structlog.get_logger(__name__)

FAULT_TO_CATEGORY: dict[str, str] = {
    "cpu": "resource",
    "mem": "resource",
    "disk": "resource",
    "delay": "network",
    "loss": "network",
    "socket": "network",
    "f1": "code",
    "f2": "code",
    "f3": "code",
    "f4": "code",
    "f5": "code",
}

_TWO_SHOT_EXAMPLES = """Example 1:
Incident symptom: System 'ob'. Top metric spikes: paymentservice.cpu (z=18.2), checkoutservice.latency-90 (z=7.4). Error logs: checkoutservice: rpc error code = DeadlineExceeded calling paymentservice.
Retrieved context: Runbook notes CPU saturation on leaf service causes upstream latency cascade.
Output JSON: {"top_services": ["paymentservice", "checkoutservice", "frontend"], "fault": "cpu", "explanation": "paymentservice exhibits the primary CPU saturation spike (z=18.2) while checkoutservice latency and DeadlineExceeded errors are downstream propagation."}

Example 2:
Incident symptom: System 'tt'. Top metric spikes: ts-route-service.latency-90 (z=9.5), ts-travel-service.latency-90 (z=6.1). Error logs: ts-route-service: ERROR NullPointerException in RouteController.
Retrieved context: Code-level bugs occur with flat CPU/mem and localized exception templates.
Output JSON: {"top_services": ["ts-route-service", "ts-travel-service", "ts-ui-dashboard"], "fault": "f1", "explanation": "CPU and memory remain normal while ts-route-service logs localized NullPointerException errors and drives upstream travel-service latency."}
"""


@dataclass(frozen=True)
class RetrievalMetrics:
    mode: RetrievalMode
    cases: int
    service_hit_at_5: float
    fault_hit_at_5: float
    mrr: float


@dataclass(frozen=True)
class RagVariantMetrics:
    variant: str
    cases: int
    top1_service_acc: float
    top3_service_acc: float
    fault_acc: float
    mrr: float
    judge_context_relevance: float
    judge_faithfulness: float
    avg_latency_ms: float
    cost_usd: float


def extract_json_object(raw_text: str) -> dict[str, Any]:
    """Parse a JSON object cleanly even if the model wraps it in markdown fences."""
    cleaned = raw_text.strip()
    fence_match = re.search(r"```(?:json)?\s*(\{.*?\})\s*```", cleaned, re.DOTALL)
    if fence_match:
        cleaned = fence_match.group(1)
    else:
        brace_match = re.search(r"\{.*\}", cleaned, re.DOTALL)
        if brace_match:
            cleaned = brace_match.group(0)
    try:
        parsed = json.loads(cleaned)
        return parsed if isinstance(parsed, dict) else {}
    except json.JSONDecodeError:
        return {}


def _load_baselines_from_db(dsn: str) -> dict[BaselineKey, ServiceBaseline]:
    baselines: dict[BaselineKey, ServiceBaseline] = {}
    with psycopg.connect(dsn, connect_timeout=5) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT system, service, metric_name, mean, std, p50, p95, p99,
                   sample_count, source_case_count, source_case_ids
            FROM service_baselines
            """
        )
        for row in cur.fetchall():
            b = ServiceBaseline(
                system=str(row[0]),
                service=str(row[1]),
                metric_name=str(row[2]),
                mean=float(row[3]),
                std=float(row[4]),
                p50=float(row[5]),
                p95=float(row[6]),
                p99=float(row[7]),
                sample_count=int(row[8]),
                source_case_count=int(row[9]),
                source_case_ids=list(row[10] or []),
            )
            baselines[BaselineKey(b.system, b.service, b.metric_name)] = b
    return baselines


def _build_observable_symptom(
    *,
    case_id: str,
    system: str,
    inject_time: int,
    raw_dir: Path,
    baselines: dict[BaselineKey, ServiceBaseline],
) -> tuple[str, str]:
    """Build an unbiased search query and detailed symptom brief strictly from observable signals."""
    case_dir = raw_dir / case_id
    metrics_df = pd.read_parquet(case_dir / "metrics.parquet")
    fault_df = metrics_df[metrics_df["time"] >= inject_time]

    scored: list[tuple[float, str, str, float, float]] = []
    for col in fault_df.columns:
        parsed = parse_metric_column(str(col))
        if parsed is None:
            continue
        service, metric_name = parsed
        baseline = baselines.get(BaselineKey(system, service, metric_name))
        if baseline is None:
            continue
        vals = pd.to_numeric(fault_df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        finite = vals[np.isfinite(vals)]
        if finite.size == 0:
            continue
        peak = float(np.max(finite))
        z_score = (peak - baseline.mean) / max(baseline.std, 1e-6)
        if z_score > 0:
            scored.append((z_score, service, metric_name, peak, baseline.mean))

    scored.sort(key=lambda x: x[0], reverse=True)
    top_metrics = scored[:5]

    error_snippets: list[str] = []
    logs_path = case_dir / "logs.parquet"
    if logs_path.exists():
        logs_df = pd.read_parquet(logs_path)
        post_logs = logs_df[logs_df["timestamp"] >= inject_time]
        mined = mine_log_templates(post_logs, system=system, max_rows_per_service=1500)
        error_snippets = [
            f"{t.service}: {t.template_text[:180]}"
            for t in sorted(mined, key=lambda r: (-r.error_rate, -r.sample_count))
            if t.error_rate > 0
        ][:3]

    query_terms = [f"{svc} {metric}" for _, svc, metric, _, _ in top_metrics[:3]]
    if error_snippets:
        query_terms.append(error_snippets[0][:120])
    search_query = " ".join(query_terms) or f"{system} microservice error latency"

    metric_lines = (
        "\n".join(
            f"- {svc}.{metric}: peak={peak:.2f}, baseline_mean={mean:.2f}, z_score={z:.1f}"
            for z, svc, metric, peak, mean in top_metrics
        )
        or "- No strong metric spikes above baseline."
    )
    log_lines = (
        "\n".join(f"- {snippet}" for snippet in error_snippets)
        or "- No error/warning log templates detected."
    )
    symptom_brief = (
        f"System: {system}\n"
        f"Top post-fault metric deviations (vs 80% normal baselines):\n{metric_lines}\n"
        f"Top post-fault error/warning log templates:\n{log_lines}"
    )
    return search_query, symptom_brief


def _score_retrieval_hits(
    hits: list[SearchHit], *, gt_service: str, gt_fault: str
) -> tuple[bool, bool, float]:
    gt_svc_l = gt_service.lower()
    gt_fault_l = gt_fault.lower()
    gt_cat = FAULT_TO_CATEGORY.get(gt_fault_l, "")

    service_hit = False
    fault_hit = False
    rr = 0.0

    for rank, hit in enumerate(hits, start=1):
        haystack = f"{hit.title} {hit.content} {json.dumps(hit.metadata)}".lower()
        svc_match = gt_svc_l in haystack
        fault_match = (gt_fault_l in haystack) or (bool(gt_cat) and gt_cat in haystack)
        if svc_match:
            service_hit = True
        if fault_match:
            fault_hit = True
        if rr == 0.0 and svc_match:
            rr = 1.0 / rank

    return service_hit, fault_hit, rr


def score_prediction(
    predicted_services: list[str],
    predicted_fault: str,
    *,
    gt_service: str,
    gt_fault: str,
) -> tuple[bool, bool, bool, float]:
    """Compute deterministic Top-1, Top-3, Fault exact-match, and Reciprocal Rank."""
    normalized = [s.strip().lower() for s in predicted_services if s.strip()]
    gt_s = gt_service.strip().lower()
    gt_f = gt_fault.strip().lower()

    top1 = bool(normalized) and normalized[0] == gt_s
    top3 = gt_s in normalized[:3]
    fault_ok = predicted_fault.strip().lower() == gt_f
    rr = 0.0
    for rank, svc in enumerate(normalized, start=1):
        if svc == gt_s:
            rr = 1.0 / rank
            break
    return top1, top3, fault_ok, rr


def _format_context(hits: list[SearchHit]) -> str:
    if not hits:
        return "(no documents retrieved)"
    lines = []
    for idx, hit in enumerate(hits, start=1):
        lines.append(
            f"[{idx}] ({hit.collection}) {hit.title}: {hit.content[:260].replace(chr(10), ' ')}"
        )
    return "\n".join(lines)


def _judge_response(
    gateway: OpenRouterGateway,
    *,
    symptom_brief: str,
    retrieved_context: str,
    prediction_json: str,
) -> tuple[float, float, float]:
    prompt = (
        "You are an impartial SRE evaluation judge. Score the RAG system on two 1-5 rubrics:\n"
        "1. context_relevance (1=irrelevant, 5=directly useful runbooks/past incidents/templates)\n"
        "2. faithfulness (1=hallucinated/unsupported, 5=strictly grounded in the telemetry & context)\n"
        'Return ONLY valid JSON: {"context_relevance": <1-5>, "faithfulness": <1-5>, "reason": "<short>"}\n\n'
        f"OBSERVED TELEMETRY:\n{symptom_brief}\n\n"
        f"RETRIEVED CONTEXT:\n{retrieved_context}\n\n"
        f"MODEL PREDICTION:\n{prediction_json}"
    )
    resp = gateway.chat(
        tier=ModelTier.JUDGE,
        messages=[{"role": "user", "content": prompt}],
        temperature=0.0,
        max_tokens=2048,
        reasoning_effort="low",
    )
    parsed = extract_json_object(resp.content)
    if "context_relevance" not in parsed or "faithfulness" not in parsed:
        raise RuntimeError(f"Judge model {resp.model} returned non-JSON: {resp.content[:200]!r}")
    rel = float(np.clip(float(parsed["context_relevance"]), 1.0, 5.0))
    faith = float(np.clip(float(parsed["faithfulness"]), 1.0, 5.0))
    return rel, faith, resp.cost_usd


def generate_benchmark_chart(
    retrieval_results: list[RetrievalMetrics],
    rag_results: list[RagVariantMetrics],
    output_path: Path,
    *,
    model_reasoning: str,
    model_judge: str,
) -> Path:
    """Render a clean 2-panel benchmark figure comparing retrieval modes and baseline RAG."""
    import matplotlib
    import matplotlib.pyplot as plt

    matplotlib.use("Agg")
    output_path.parent.mkdir(parents=True, exist_ok=True)

    plt.style.use("dark_background")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(13.5, 5.2), dpi=160)
    fig.patch.set_facecolor("#0f172a")
    for ax in (ax1, ax2):
        ax.set_facecolor("#1e293b")
        ax.spines["top"].set_visible(False)
        ax.spines["right"].set_visible(False)
        ax.grid(axis="y", linestyle="--", alpha=0.25)

    # Panel 1: Retrieval comparison (Dense vs Lexical vs Hybrid RRF)
    modes = [r.mode.upper() for r in retrieval_results]
    x1 = np.arange(len(modes))
    width = 0.25
    svc_vals = [r.service_hit_at_5 * 100 for r in retrieval_results]
    fault_vals = [r.fault_hit_at_5 * 100 for r in retrieval_results]
    mrr_vals = [r.mrr * 100 for r in retrieval_results]

    b1 = ax1.bar(x1 - width, svc_vals, width, label="Service Hit@5", color="#38bdf8")
    b2 = ax1.bar(x1, fault_vals, width, label="Fault Hit@5", color="#34d399")
    b3 = ax1.bar(x1 + width, mrr_vals, width, label="Service MRR", color="#a78bfa")

    ax1.set_title("Retrieval Quality (PostgreSQL pgvector + tsvector)", fontsize=11, pad=26)
    ax1.set_xticks(x1)
    ax1.set_xticklabels(modes, fontsize=10)
    ax1.set_ylabel("Score (%)")
    ax1.set_ylim(0, 115)
    ax1.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=3,
        frameon=False,
        fontsize=8.5,
    )
    for bars in (b1, b2, b3):
        for bar in bars:
            h = bar.get_height()
            ax1.text(
                bar.get_x() + bar.get_width() / 2,
                h + 2,
                f"{h:.0f}%",
                ha="center",
                va="bottom",
                fontsize=8,
            )

    # Panel 2: Baseline Naive RAG (0-Shot vs 2-Shot) + LLM-as-a-Judge
    metrics_labels = [
        "Top-1\nService",
        "Top-3\nService",
        "Fault\nAcc",
        "Judge\nRelev.",
        "Judge\nFaith.",
    ]
    x2 = np.arange(len(metrics_labels))
    w2 = 0.34
    colors = ["#f59e0b", "#60a5fa"]

    for idx, res in enumerate(rag_results):
        vals = [
            res.top1_service_acc * 100,
            res.top3_service_acc * 100,
            res.fault_acc * 100,
            (res.judge_context_relevance / 5.0) * 100,
            (res.judge_faithfulness / 5.0) * 100,
        ]
        offset = -w2 / 2 if idx == 0 else w2 / 2
        bars = ax2.bar(x2 + offset, vals, w2, label=res.variant, color=colors[idx % len(colors)])
        for i, bar in enumerate(bars):
            h = bar.get_height()
            label = f"{h / 20.0:.1f}/5" if i >= 3 else f"{h:.0f}%"
            ax2.text(
                bar.get_x() + bar.get_width() / 2,
                h + 2,
                label,
                ha="center",
                va="bottom",
                fontsize=8,
            )

    ax2.set_title(
        f"Pre-Agentic Baseline RAG ({model_reasoning.split('/')[-1]})\n"
        f"Judge: {model_judge.split('/')[-1]} (10 Held-Out Cases)",
        fontsize=10.5,
        pad=26,
    )
    ax2.set_xticks(x2)
    ax2.set_xticklabels(metrics_labels, fontsize=9)
    ax2.set_ylabel("Accuracy / Normalized Judge Score (%)")
    ax2.set_ylim(0, 115)
    ax2.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, 1.0),
        ncol=2,
        frameon=False,
        fontsize=8.5,
    )

    fig.suptitle(
        "Phase 2 Baseline Benchmark — Standard Hybrid RAG (Before Agentic LangGraph + MCP)",
        fontsize=13,
        fontweight="bold",
        y=0.98,
    )
    plt.tight_layout(rect=(0, 0, 1, 0.93))
    fig.savefig(output_path, facecolor=fig.get_facecolor())
    plt.close(fig)
    return output_path


class _CachingEmbedder:
    """Memoizes query embeddings across Dense and Hybrid passes to avoid redundant API calls."""

    def __init__(self, inner: OpenRouterEmbedder) -> None:
        self._inner = inner
        self._cache: dict[str, list[float]] = {}

    @property
    def dimensions(self) -> int:
        return self._inner.dimensions

    def embed_texts(self, texts: Any) -> list[list[float]]:
        missing = [t for t in texts if t not in self._cache]
        if missing:
            vecs = self._inner.embed_texts(missing)
            for text, vec in zip(missing, vecs, strict=True):
                self._cache[text] = vec
        return [self._cache[t] for t in texts]


def run_baseline_eval(
    *,
    data_dir: Path = Path("data"),
    report_path: Path = Path("docs/benchmarks/phase2_baseline_eval.json"),
    chart_path: Path = Path("docs/assets/baseline_rag_benchmark.png"),
) -> dict[str, Any]:
    """Run retrieval and 0-shot vs 2-shot baseline RAG benchmarks on the held-out 20% dev split."""
    settings = get_settings()
    configure_logging(log_level=settings.log_level, json_logs=False)

    manifest = load_manifest(data_dir / "manifests" / "split_manifest.json")
    cases_df = pd.read_parquet(data_dir / "raw" / "cases.parquet").set_index("case")
    baselines = _load_baselines_from_db(settings.postgres_dsn)

    embedder = _CachingEmbedder(
        OpenRouterEmbedder(
            api_key=settings.openrouter_api_key.get_secret_value(),
            model=settings.embedding_model,
            dimensions=settings.embedding_dimensions,
            base_url=settings.openrouter_base_url,
            request_delay_seconds=0.25,
        )
    )
    retriever = HybridRetriever(settings.postgres_dsn, embedder)
    gateway = OpenRouterGateway(GatewayConfig.from_settings(settings))

    # Precompute unbiased observable symptom queries for all held-out test cases.
    case_payloads: list[dict[str, Any]] = []
    for case_id in manifest.test_cases:
        row = cases_df.loc[case_id]
        system = str(row["system"])
        query, brief = _build_observable_symptom(
            case_id=case_id,
            system=system,
            inject_time=int(row["inject_time"]),
            raw_dir=data_dir / "raw",
            baselines=baselines,
        )
        case_payloads.append(
            {
                "case_id": case_id,
                "system": system,
                "gt_service": str(row["root_cause_service"]),
                "gt_fault": str(row["fault"]),
                "query": query,
                "brief": brief,
            }
        )

    # 1. Compare Dense vs Lexical vs Hybrid retrieval across kb_documents, postmortems, log_templates
    retrieval_summary: list[RetrievalMetrics] = []
    hybrid_hits_by_case: dict[str, list[SearchHit]] = {}

    for mode in ("dense", "lexical", "hybrid"):
        svc_hits = 0
        fault_hits = 0
        rr_sum = 0.0
        for item in case_payloads:
            # Retrieve balanced context: top 3 KB/postmortems + top 2 log templates so logs don't crowd out runbooks.
            kb_hits = retriever.search(
                item["query"],
                mode=mode,  # type: ignore[arg-type]
                system=item["system"],
                collections=("kb_documents", "historical_postmortems"),
                top_k=3,
            )
            log_hits = retriever.search(
                item["query"],
                mode=mode,  # type: ignore[arg-type]
                system=item["system"],
                collections=("log_templates",),
                top_k=2,
            )
            combined = kb_hits + log_hits
            if mode == "hybrid":
                hybrid_hits_by_case[item["case_id"]] = combined

            s_ok, f_ok, rr = _score_retrieval_hits(
                combined, gt_service=item["gt_service"], gt_fault=item["gt_fault"]
            )
            svc_hits += int(s_ok)
            fault_hits += int(f_ok)
            rr_sum += rr

        n = len(case_payloads)
        retrieval_summary.append(
            RetrievalMetrics(
                mode=mode,  # type: ignore[arg-type]
                cases=n,
                service_hit_at_5=svc_hits / n,
                fault_hit_at_5=fault_hits / n,
                mrr=rr_sum / n,
            )
        )

    # 2. Evaluate Standard (Non-Agentic) Hybrid RAG: 0-Shot vs 2-Shot + Muse Ember Judge
    rag_summary: list[RagVariantMetrics] = []
    per_case_records: list[dict[str, Any]] = []

    for variant_name, use_few_shot in (("0-Shot Hybrid RAG", False), ("2-Shot Hybrid RAG", True)):
        top1_hits = 0
        top3_hits = 0
        fault_hits = 0
        rr_sum = 0.0
        rel_sum = 0.0
        faith_sum = 0.0
        latency_sum = 0.0
        variant_cost = 0.0

        for item in case_payloads:
            context_text = _format_context(hybrid_hits_by_case[item["case_id"]])
            few_shot_block = f"{_TWO_SHOT_EXAMPLES}\n" if use_few_shot else ""
            prompt = (
                "You are an SRE diagnosing a microservice incident using telemetry and retrieved RAG context.\n"
                "Predict the top 3 most likely root-cause service names (exact service names from the telemetry/context) "
                "and the fault label (one of: cpu, mem, disk, delay, loss, socket, f1, f2, f3, f4, f5).\n"
                'Respond ONLY with valid JSON: {"top_services": ["svc1", "svc2", "svc3"], "fault": "<fault>", "explanation": "<1-2 grounded sentences>"}\n\n'
                f"{few_shot_block}"
                f"INCIDENT TELEMETRY:\n{item['brief']}\n\n"
                f"RETRIEVED HYBRID RAG CONTEXT:\n{context_text}"
            )
            chat_resp = gateway.chat(
                tier=ModelTier.REASONING,
                messages=[{"role": "user", "content": prompt}],
                temperature=0.0,
                max_tokens=2048,
                reasoning_effort="low",
            )
            parsed = extract_json_object(chat_resp.content)
            top_services = [str(s) for s in (parsed.get("top_services") or [])]
            pred_fault = str(parsed.get("fault") or "")

            top1, top3, fault_ok, rr = score_prediction(
                top_services,
                pred_fault,
                gt_service=item["gt_service"],
                gt_fault=item["gt_fault"],
            )
            rel, faith, judge_cost = _judge_response(
                gateway,
                symptom_brief=item["brief"],
                retrieved_context=context_text,
                prediction_json=chat_resp.content,
            )

            top1_hits += int(top1)
            top3_hits += int(top3)
            fault_hits += int(fault_ok)
            rr_sum += rr
            rel_sum += rel
            faith_sum += faith
            latency_sum += chat_resp.latency_ms
            variant_cost += chat_resp.cost_usd + judge_cost

            per_case_records.append(
                {
                    "variant": variant_name,
                    "case_id": item["case_id"],
                    "gt_service": item["gt_service"],
                    "gt_fault": item["gt_fault"],
                    "predicted_services": top_services[:3],
                    "predicted_fault": pred_fault,
                    "top1": top1,
                    "top3": top3,
                    "fault_ok": fault_ok,
                    "judge_relevance": rel,
                    "judge_faithfulness": faith,
                    "model": chat_resp.model,
                }
            )

        n = len(case_payloads)
        rag_summary.append(
            RagVariantMetrics(
                variant=variant_name,
                cases=n,
                top1_service_acc=top1_hits / n,
                top3_service_acc=top3_hits / n,
                fault_acc=fault_hits / n,
                mrr=rr_sum / n,
                judge_context_relevance=rel_sum / n,
                judge_faithfulness=faith_sum / n,
                avg_latency_ms=latency_sum / n,
                cost_usd=variant_cost,
            )
        )

    generate_benchmark_chart(
        retrieval_summary,
        rag_summary,
        chart_path,
        model_reasoning=settings.model_reasoning,
        model_judge=settings.model_judge,
    )

    report = {
        "profile": manifest.profile.value,
        "test_cases_count": len(case_payloads),
        "embedding_model": settings.embedding_model,
        "model_reasoning": settings.model_reasoning,
        "model_judge": settings.model_judge,
        "total_gateway_cost_usd": round(gateway.total_cost_usd, 6),
        "total_gateway_tokens": gateway.total_tokens,
        "retrieval": [asdict(r) for r in retrieval_summary],
        "baseline_rag": [asdict(r) for r in rag_summary],
        "cases": per_case_records,
    }
    report_path.parent.mkdir(parents=True, exist_ok=True)
    report_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")

    logger.info(
        "baseline_eval_complete",
        cases=len(case_payloads),
        total_cost_usd=round(gateway.total_cost_usd, 5),
        chart=str(chart_path),
        report=str(report_path),
    )
    return report


if __name__ == "__main__":
    run_baseline_eval()
