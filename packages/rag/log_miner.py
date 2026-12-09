"""Drain3 log template mining to compress noisy log streams before embedding."""

from __future__ import annotations

import hashlib
import logging
import re
from dataclasses import dataclass

import pandas as pd
from drain3 import TemplateMiner
from drain3.masking import MaskingInstruction
from drain3.template_miner_config import TemplateMinerConfig

# Drain3 logs an INFO line on every miner initialization; silence it to keep CLI output readable.
logging.getLogger("drain3").setLevel(logging.WARNING)

# Require a non-dot delimiter before 5xx HTTP status codes so timestamp milliseconds like
# `17:17:10.503 INFO` never match as HTTP 503 errors.
ERROR_LOG_PATTERN = re.compile(
    r"(?:\b(?:error|warn|warning|fatal|exception|traceback|timeout|deadlineexceeded|unavailable|"
    r"refused|failed|oomkilled|panic|segfault)\b|(?:^|[\s\"=:])(?:500|502|503|504)\b)",
    re.IGNORECASE,
)

_DEFAULT_MASKING: tuple[tuple[str, str], ...] = (
    (r"\d{4}-\d{2}-\d{2}[T ]\d{2}:\d{2}:\d{2}(?:[.,]\d+)?(?:Z|[+-]\d{2}:?\d{2})?", "TS"),
    (r"[0-9a-fA-F]{8}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{4}-[0-9a-fA-F]{12}", "UUID"),
    (r"\b\d{1,3}(?:\.\d{1,3}){3}(?::\d+)?\b", "IP"),
    (r"\b\d+(?:\.\d+)?(?:ms|us|ns|s)\b", "DUR"),
    (r"\b0x[0-9a-fA-F]+\b", "HEX"),
    (r"\b\d+\b", "NUM"),
)


@dataclass(frozen=True)
class LogTemplateRecord:
    """Aggregated Drain3 log template ready for PostgreSQL storage and embedding."""

    system: str
    service: str
    template_id: str
    template_text: str
    sample_count: int
    error_rate: float


def build_drain3_miner() -> TemplateMiner:
    """Create a configured Drain3 `TemplateMiner` with standard SRE token masking."""
    config = TemplateMinerConfig()
    config.drain_sim_th = 0.5
    config.drain_depth = 4
    config.drain_max_children = 100
    config.masking_instructions = [
        MaskingInstruction(pattern, mask_with) for pattern, mask_with in _DEFAULT_MASKING
    ]
    return TemplateMiner(config=config)


def stable_template_id(system: str, service: str, template_text: str) -> str:
    """Derive an order-independent ID so repeated indexing runs upsert idempotently."""
    digest = hashlib.sha256(f"{system}|{service}|{template_text}".encode()).hexdigest()
    return f"tpl_{digest[:16]}"


def is_error_log(message: str) -> bool:
    """Return True if a log line contains error, exception, timeout, or 5xx indicators."""
    return bool(ERROR_LOG_PATTERN.search(message))


def mine_log_templates(
    logs_df: pd.DataFrame,
    *,
    system: str,
    max_rows_per_service: int | None = None,
) -> list[LogTemplateRecord]:
    """Compress raw log rows into per-service Drain3 templates with error-rate statistics.

    Running Drain3 before embedding collapses millions of repetitive request logs into
    a compact set of structural templates so vector search surfaces rare error signatures.
    """
    required = {"container_name", "message"}
    missing = required - set(logs_df.columns)
    if missing:
        raise ValueError(f"logs_df missing required columns: {sorted(missing)}")
    if logs_df.empty:
        return []

    records: list[LogTemplateRecord] = []
    for service_raw, group in logs_df.groupby("container_name", sort=True):
        service = str(service_raw)
        messages = group["message"].dropna().astype(str)
        if max_rows_per_service is not None:
            messages = messages.iloc[:max_rows_per_service]

        miner = build_drain3_miner()
        cluster_counts: dict[int, int] = {}
        cluster_errors: dict[int, int] = {}

        for message in messages:
            text = message.strip()
            if not text:
                continue
            result = miner.add_log_message(text)
            cluster_id = int(result["cluster_id"])
            cluster_counts[cluster_id] = cluster_counts.get(cluster_id, 0) + 1
            if is_error_log(text):
                cluster_errors[cluster_id] = cluster_errors.get(cluster_id, 0) + 1

        # Re-read finalized cluster templates after all messages have updated wildcards.
        by_template: dict[str, tuple[int, int]] = {}
        for cluster in miner.drain.clusters:
            count = cluster_counts.get(cluster.cluster_id, 0)
            if count == 0:
                continue
            err_count = cluster_errors.get(cluster.cluster_id, 0)
            tpl_text = str(cluster.get_template())
            prev_c, prev_e = by_template.get(tpl_text, (0, 0))
            by_template[tpl_text] = (prev_c + count, prev_e + err_count)

        for tpl_text, (count, err_count) in sorted(by_template.items()):
            records.append(
                LogTemplateRecord(
                    system=system,
                    service=service,
                    template_id=stable_template_id(system, service, tpl_text),
                    template_text=tpl_text,
                    sample_count=count,
                    error_rate=err_count / count,
                )
            )

    return records


def merge_template_records(records: list[LogTemplateRecord]) -> list[LogTemplateRecord]:
    """Merge template statistics across multiple training cases by `(system, service, template_id)`."""
    merged: dict[tuple[str, str, str], tuple[str, int, float]] = {}
    for rec in records:
        key = (rec.system, rec.service, rec.template_id)
        if key not in merged:
            merged[key] = (rec.template_text, rec.sample_count, rec.error_rate * rec.sample_count)
        else:
            tpl_text, count, err_sum = merged[key]
            merged[key] = (
                tpl_text,
                count + rec.sample_count,
                err_sum + rec.error_rate * rec.sample_count,
            )

    return [
        LogTemplateRecord(
            system=system,
            service=service,
            template_id=template_id,
            template_text=tpl_text,
            sample_count=count,
            error_rate=err_sum / count if count > 0 else 0.0,
        )
        for (system, service, template_id), (tpl_text, count, err_sum) in sorted(merged.items())
    ]
