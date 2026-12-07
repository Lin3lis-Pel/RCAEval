"""Runbook Markdown loader and 80%-split historical incident postmortem generator."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd

from packages.common.schemas import SplitManifest
from packages.rag.log_miner import mine_log_templates
from services.pipeline.baselines import BaselineKey, ServiceBaseline, parse_metric_column

DEFAULT_RUNBOOKS_DIR = Path("data/runbooks")
_MIN_STD_EPSILON = 1e-6


@dataclass(frozen=True)
class KBDocumentRecord:
    """Curated SRE runbook or service topology document ready for hybrid indexing."""

    doc_id: str
    source_path: str
    doc_type: str
    system: str | None
    fault_category: str | None
    title: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PostmortemRecord:
    """Structured historical incident memory card built strictly from `manifest.train_cases`."""

    case_id: str
    system: str
    root_cause_service: str
    fault: str
    fault_description: str
    summary: str
    symptom_fingerprint: dict[str, Any]


def _parse_frontmatter(raw_text: str, source: Path) -> tuple[dict[str, str], str]:
    lines = raw_text.splitlines()
    if not lines or lines[0].strip() != "---":
        raise ValueError(f"Runbook file missing YAML frontmatter: {source}")

    meta: dict[str, str] = {}
    end_idx: int | None = None
    for idx in range(1, len(lines)):
        line = lines[idx].strip()
        if line == "---":
            end_idx = idx
            break
        if ":" not in line:
            continue
        key, val = line.split(":", 1)
        meta[key.strip()] = val.strip()

    if end_idx is None:
        raise ValueError(f"Unterminated YAML frontmatter in {source}")

    body = "\n".join(lines[end_idx + 1 :]).strip()
    return meta, body


def load_runbook_documents(runbooks_dir: Path = DEFAULT_RUNBOOKS_DIR) -> list[KBDocumentRecord]:
    """Load Markdown SRE runbooks and topology docs from `runbooks_dir`."""
    if not runbooks_dir.exists():
        raise FileNotFoundError(f"Runbooks directory does not exist: {runbooks_dir}")

    documents: list[KBDocumentRecord] = []
    for md_path in sorted(runbooks_dir.glob("*.md")):
        meta, body = _parse_frontmatter(md_path.read_text(encoding="utf-8"), md_path)
        doc_id = meta.get("doc_id") or md_path.stem
        doc_type = meta.get("doc_type", "runbook")
        title = meta.get("title", doc_id)
        documents.append(
            KBDocumentRecord(
                doc_id=doc_id,
                source_path=md_path.as_posix(),
                doc_type=doc_type,
                system=meta.get("system"),
                fault_category=meta.get("fault_category"),
                title=title,
                content=body,
                metadata={
                    k: v
                    for k, v in meta.items()
                    if k not in {"doc_id", "doc_type", "system", "fault_category", "title"}
                },
            )
        )
    return documents


def _top_metric_anomalies(
    metrics_df: pd.DataFrame,
    *,
    system: str,
    inject_time: int,
    baseline_map: dict[BaselineKey, ServiceBaseline],
    top_k: int = 5,
) -> list[dict[str, Any]]:
    fault_df = metrics_df[metrics_df["time"] >= inject_time]
    if fault_df.empty:
        return []

    scored: list[dict[str, Any]] = []
    for col in fault_df.columns:
        parsed = parse_metric_column(str(col))
        if parsed is None:
            continue
        service, metric_name = parsed
        baseline = baseline_map.get(
            BaselineKey(system=system, service=service, metric_name=metric_name)
        )
        if baseline is None:
            continue

        values = pd.to_numeric(fault_df[col], errors="coerce").dropna().to_numpy(dtype=np.float64)
        finite = values[np.isfinite(values)]
        if finite.size == 0:
            continue

        peak = float(np.max(finite))
        denom = max(baseline.std, _MIN_STD_EPSILON)
        z_score = (peak - baseline.mean) / denom
        if z_score > 0:
            scored.append(
                {
                    "service": service,
                    "metric": metric_name,
                    "peak": round(peak, 4),
                    "baseline_mean": round(baseline.mean, 4),
                    "z_score": round(float(z_score), 2),
                }
            )

    scored.sort(key=lambda item: float(item["z_score"]), reverse=True)
    return scored[:top_k]


def build_historical_postmortems(
    manifest: SplitManifest,
    cases_df: pd.DataFrame,
    raw_dir: Path,
    baselines: list[ServiceBaseline],
    *,
    max_log_rows_per_service: int = 2000,
) -> list[PostmortemRecord]:
    """Build structured historical incident cards strictly from `manifest.train_cases`.

    Never reads `manifest.test_cases`, preserving zero-leakage evaluation on the 20% split.
    """
    required = {"case", "system", "root_cause_service", "fault", "inject_time"}
    missing = required - set(cases_df.columns)
    if missing:
        raise ValueError(f"cases_df missing required columns: {sorted(missing)}")

    baseline_map = {BaselineKey(b.system, b.service, b.metric_name): b for b in baselines}
    meta_by_case = cases_df.set_index("case").to_dict("index")

    postmortems: list[PostmortemRecord] = []
    for case_id in manifest.train_cases:
        if case_id not in meta_by_case:
            raise KeyError(f"Train case '{case_id}' not found in cases_df")

        meta = meta_by_case[case_id]
        system = str(meta["system"])
        root_cause_service = str(meta["root_cause_service"])
        fault = str(meta["fault"])
        fault_desc = str(meta.get("fault_description") or "")
        inject_time = int(meta["inject_time"])

        case_dir = raw_dir / case_id
        metrics_df = pd.read_parquet(case_dir / "metrics.parquet")
        top_anomalies = _top_metric_anomalies(
            metrics_df,
            system=system,
            inject_time=inject_time,
            baseline_map=baseline_map,
        )

        error_templates: list[str] = []
        logs_path = case_dir / "logs.parquet"
        if logs_path.exists():
            logs_df = pd.read_parquet(logs_path)
            post_logs = logs_df[logs_df["timestamp"] >= inject_time]
            mined = mine_log_templates(
                post_logs,
                system=system,
                max_rows_per_service=max_log_rows_per_service,
            )
            error_templates = [
                f"{t.service}: {t.template_text}"
                for t in sorted(mined, key=lambda r: (-r.error_rate, -r.sample_count))
                if t.error_rate > 0
            ][:5]

        anomaly_text = (
            "; ".join(
                f"{a['service']}.{a['metric']} (z={a['z_score']}, peak={a['peak']})"
                for a in top_anomalies
            )
            or "no strong metric spike above baseline"
        )
        log_text = "; ".join(error_templates) or "no error log templates captured"

        summary = (
            f"Historical Incident {case_id} on system '{system}': "
            f"Root cause service was '{root_cause_service}' with fault '{fault}'"
            f"{f' ({fault_desc})' if fault_desc else ''}. "
            f"Top post-injection metric anomalies: {anomaly_text}. "
            f"Notable error log templates: {log_text}."
        )

        postmortems.append(
            PostmortemRecord(
                case_id=case_id,
                system=system,
                root_cause_service=root_cause_service,
                fault=fault,
                fault_description=fault_desc,
                summary=summary,
                symptom_fingerprint={
                    "top_metric_anomalies": top_anomalies,
                    "top_error_templates": error_templates,
                },
            )
        )

    return postmortems
