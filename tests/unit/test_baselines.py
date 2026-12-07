"""Seam tests for 80%-split pre-injection normal service baseline computation."""

from pathlib import Path

import pandas as pd
import pytest

from packages.common.schemas import DatasetProfile, SplitManifest
from services.pipeline.baselines import compute_service_baselines


def _write_case_metrics(raw_dir: Path, case_id: str, rows: list[dict[str, float | int]]) -> None:
    case_dir = raw_dir / case_id
    case_dir.mkdir(parents=True, exist_ok=True)
    pd.DataFrame(rows).to_parquet(case_dir / "metrics.parquet", index=False)


@pytest.mark.unit
def test_compute_service_baselines_excludes_post_inject_spikes_and_test_cases(
    tmp_path: Path,
) -> None:
    manifest = SplitManifest(
        profile=DatasetProfile.DEV,
        train_cases=["re2ob_cart_cpu_1", "re2ob_cart_mem_1"],
        test_cases=["re2ob_cart_cpu_2"],
    )
    cases_df = pd.DataFrame(
        [
            {"case": "re2ob_cart_cpu_1", "system": "ob", "inject_time": 1003},
            {"case": "re2ob_cart_mem_1", "system": "ob", "inject_time": 2003},
            {"case": "re2ob_cart_cpu_2", "system": "ob", "inject_time": 3003},
        ]
    )

    # Pre-injection values are ~10.0; post-injection spikes to 9999.0 must be excluded.
    _write_case_metrics(
        tmp_path,
        "re2ob_cart_cpu_1",
        [
            {"time": 1000, "cartservice_cpu": 10.0, "cartservice_latency-90": 5.0},
            {"time": 1001, "cartservice_cpu": 12.0, "cartservice_latency-90": 7.0},
            {"time": 1002, "cartservice_cpu": 8.0, "cartservice_latency-90": 6.0},
            {"time": 1003, "cartservice_cpu": 9999.0, "cartservice_latency-90": 9999.0},
            {"time": 1004, "cartservice_cpu": 9999.0, "cartservice_latency-90": 9999.0},
        ],
    )
    _write_case_metrics(
        tmp_path,
        "re2ob_cart_mem_1",
        [
            {"time": 2000, "cartservice_cpu": 10.0, "cartservice_latency-90": 6.0},
            {"time": 2003, "cartservice_cpu": 8888.0, "cartservice_latency-90": 8888.0},
        ],
    )
    # Held-out test case has huge pre-fault values that would skew baselines if leaked.
    _write_case_metrics(
        tmp_path,
        "re2ob_cart_cpu_2",
        [
            {"time": 3000, "cartservice_cpu": 50000.0, "cartservice_latency-90": 50000.0},
            {"time": 3001, "cartservice_cpu": 50000.0, "cartservice_latency-90": 50000.0},
        ],
    )

    baselines = compute_service_baselines(manifest, cases_df, tmp_path)

    by_key = {(b.system, b.service, b.metric_name): b for b in baselines}
    cpu = by_key[("ob", "cartservice", "cpu")]
    lat = by_key[("ob", "cartservice", "latency-90")]

    assert cpu.mean == pytest.approx(10.0)
    assert cpu.sample_count == 4
    assert cpu.source_case_count == 2
    assert cpu.source_case_ids == ["re2ob_cart_cpu_1", "re2ob_cart_mem_1"]
    assert "re2ob_cart_cpu_2" not in cpu.source_case_ids

    assert lat.mean == pytest.approx(6.0)
    assert lat.sample_count == 4
