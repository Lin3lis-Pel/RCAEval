"""Normal pre-fault service baseline profiler computed strictly from the 80% train split."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import NamedTuple

import numpy as np
import pandas as pd
import psycopg

from packages.common.schemas import SplitManifest


class BaselineKey(NamedTuple):
    """Unique identifier for a service metric baseline."""

    system: str
    service: str
    metric_name: str


@dataclass(frozen=True)
class ServiceBaseline:
    """Normal pre-injection distribution stats persisted in PostgreSQL `service_baselines`."""

    system: str
    service: str
    metric_name: str
    mean: float
    std: float
    p50: float
    p95: float
    p99: float
    sample_count: int
    source_case_count: int
    source_case_ids: list[str]

    def robust_z_score(self, value: float, *, min_std: float = 1e-3) -> float:
        """Compute z-score with a `(p95 - p50)` dispersion floor for zero-inflated metrics."""
        scale = max(self.std, self.p95 - self.p50, min_std)
        return (value - self.mean) / scale


def parse_metric_column(column: str) -> tuple[str, str] | None:
    """Split RCAEval `<service>_<metric>` columns into `(service, metric_name)`."""
    if column == "time" or "_" not in column:
        return None
    service, metric_name = column.rsplit("_", 1)
    if not service or not metric_name:
        return None
    return service, metric_name


def compute_service_baselines(
    manifest: SplitManifest,
    cases_df: pd.DataFrame,
    raw_dir: Path,
) -> list[ServiceBaseline]:
    """Compute per-(system, service, metric) baselines strictly from pre-`inject_time` train data.

    Restricting reads to `manifest.train_cases` and `time < inject_time` prevents both
    held-out test leakage and post-injection fault spikes from distorting anomaly thresholds.
    """
    required = {"case", "system", "inject_time"}
    missing = required - set(cases_df.columns)
    if missing:
        raise ValueError(f"cases_df missing required columns: {sorted(missing)}")

    meta_by_case = cases_df.set_index("case")[["system", "inject_time"]].to_dict("index")

    values_by_key: dict[BaselineKey, list[np.ndarray]] = {}
    cases_by_key: dict[BaselineKey, set[str]] = {}

    for case_id in manifest.train_cases:
        if case_id not in meta_by_case:
            raise KeyError(f"Train case '{case_id}' not found in cases_df")

        metrics_path = raw_dir / case_id / "metrics.parquet"
        if not metrics_path.exists():
            raise FileNotFoundError(f"Missing metrics file for train case: {metrics_path}")

        system = str(meta_by_case[case_id]["system"])
        inject_time = int(meta_by_case[case_id]["inject_time"])

        df = pd.read_parquet(metrics_path)
        normal_df = df[df["time"] < inject_time]
        if normal_df.empty:
            continue

        for col in normal_df.columns:
            parsed = parse_metric_column(str(col))
            if parsed is None:
                continue
            service, metric_name = parsed
            series = pd.to_numeric(normal_df[col], errors="coerce").dropna()
            if series.empty:
                continue

            arr = series.to_numpy(dtype=np.float64)
            finite_arr = arr[np.isfinite(arr)]
            if finite_arr.size == 0:
                continue

            key = BaselineKey(system=system, service=service, metric_name=metric_name)
            values_by_key.setdefault(key, []).append(finite_arr)
            cases_by_key.setdefault(key, set()).add(case_id)

    baselines: list[ServiceBaseline] = []
    for key in sorted(values_by_key):
        combined = np.concatenate(values_by_key[key])
        source_ids = sorted(cases_by_key[key])
        p50, p95, p99 = np.percentile(combined, [50, 95, 99])
        baselines.append(
            ServiceBaseline(
                system=key.system,
                service=key.service,
                metric_name=key.metric_name,
                mean=float(np.mean(combined)),
                std=float(np.std(combined)),
                p50=float(p50),
                p95=float(p95),
                p99=float(p99),
                sample_count=int(combined.size),
                source_case_count=len(source_ids),
                source_case_ids=source_ids,
            )
        )

    return baselines


_UPSERT_BASELINE_SQL = """
INSERT INTO service_baselines (
    system, service, metric_name, mean, std, p50, p95, p99,
    sample_count, source_case_count, source_case_ids, computed_at
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s, %s, %s, NOW())
ON CONFLICT (system, service, metric_name) DO UPDATE SET
    mean = EXCLUDED.mean,
    std = EXCLUDED.std,
    p50 = EXCLUDED.p50,
    p95 = EXCLUDED.p95,
    p99 = EXCLUDED.p99,
    sample_count = EXCLUDED.sample_count,
    source_case_count = EXCLUDED.source_case_count,
    source_case_ids = EXCLUDED.source_case_ids,
    computed_at = NOW();
"""


def upsert_baselines(dsn: str, baselines: list[ServiceBaseline]) -> int:
    """Upsert normal service baselines into PostgreSQL `service_baselines`."""
    if not baselines:
        return 0
    rows = [
        (
            b.system,
            b.service,
            b.metric_name,
            b.mean,
            b.std,
            b.p50,
            b.p95,
            b.p99,
            b.sample_count,
            b.source_case_count,
            b.source_case_ids,
        )
        for b in baselines
    ]
    with psycopg.connect(dsn, connect_timeout=5) as conn, conn.transaction(), conn.cursor() as cur:
        cur.executemany(_UPSERT_BASELINE_SQL, rows)
    return len(rows)


def load_baselines(dsn: str, *, system: str | None = None) -> dict[BaselineKey, ServiceBaseline]:
    """Load 80%-split normal service baselines from PostgreSQL `service_baselines`."""
    baselines: dict[BaselineKey, ServiceBaseline] = {}
    with psycopg.connect(dsn, connect_timeout=5) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT system, service, metric_name, mean, std, p50, p95, p99,
                   sample_count, source_case_count, source_case_ids
            FROM service_baselines
            WHERE (%s::text IS NULL OR system = %s)
            """,
            (system, system),
        )
        for row in cur.fetchall():
            baseline = ServiceBaseline(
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
            baselines[BaselineKey(baseline.system, baseline.service, baseline.metric_name)] = (
                baseline
            )
    return baselines
