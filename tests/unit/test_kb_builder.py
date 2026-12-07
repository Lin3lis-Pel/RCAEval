"""Seam tests for SRE runbook loader and 80%-split historical postmortem builder."""

from pathlib import Path

import pandas as pd
import pytest

from packages.common.schemas import DatasetProfile, SplitManifest
from services.pipeline.baselines import ServiceBaseline
from services.pipeline.kb_builder import build_historical_postmortems, load_runbook_documents


@pytest.mark.unit
def test_load_runbook_documents_parses_frontmatter_and_body(tmp_path: Path) -> None:
    doc_path = tmp_path / "runbook-cpu.md"
    doc_path.write_text(
        "---\n"
        "doc_id: rb-cpu\n"
        "doc_type: runbook\n"
        "system: all\n"
        "fault_category: resource\n"
        "title: CPU Saturation Runbook\n"
        "---\n\n"
        "# CPU Saturation\n\nScale replicas when CPU z-score exceeds 4.\n",
        encoding="utf-8",
    )

    docs = load_runbook_documents(tmp_path)

    assert len(docs) == 1
    assert docs[0].doc_id == "rb-cpu"
    assert docs[0].doc_type == "runbook"
    assert docs[0].system == "all"
    assert docs[0].fault_category == "resource"
    assert docs[0].title == "CPU Saturation Runbook"
    assert "Scale replicas" in docs[0].content


@pytest.mark.unit
def test_build_historical_postmortems_uses_train_cases_only_and_captures_top_anomalies(
    tmp_path: Path,
) -> None:
    manifest = SplitManifest(
        profile=DatasetProfile.DEV,
        train_cases=["re2ob_cartservice_cpu_1"],
        test_cases=["re2ob_cartservice_cpu_2"],
    )
    cases_df = pd.DataFrame(
        [
            {
                "case": "re2ob_cartservice_cpu_1",
                "system": "ob",
                "root_cause_service": "cartservice",
                "fault": "cpu",
                "fault_description": "CPU hog on cartservice",
                "inject_time": 1002,
            },
            {
                "case": "re2ob_cartservice_cpu_2",
                "system": "ob",
                "root_cause_service": "cartservice",
                "fault": "cpu",
                "fault_description": "Held-out case",
                "inject_time": 2002,
            },
        ]
    )

    for case_id, inject in (("re2ob_cartservice_cpu_1", 1002), ("re2ob_cartservice_cpu_2", 2002)):
        case_dir = tmp_path / case_id
        case_dir.mkdir(parents=True, exist_ok=True)
        pd.DataFrame(
            [
                {"time": inject - 1, "cartservice_cpu": 10.0, "frontend_cpu": 5.0},
                {"time": inject + 1, "cartservice_cpu": 95.0, "frontend_cpu": 6.0},
            ]
        ).to_parquet(case_dir / "metrics.parquet", index=False)
        pd.DataFrame(
            [
                {
                    "timestamp": inject + 1,
                    "container_name": "cartservice",
                    "message": "ERROR worker thread starved on CPU",
                }
            ]
        ).to_parquet(case_dir / "logs.parquet", index=False)

    baselines = [
        ServiceBaseline(
            system="ob",
            service="cartservice",
            metric_name="cpu",
            mean=10.0,
            std=2.0,
            p50=10.0,
            p95=12.0,
            p99=13.0,
            sample_count=100,
            source_case_count=1,
            source_case_ids=["re2ob_cartservice_cpu_1"],
        )
    ]

    postmortems = build_historical_postmortems(manifest, cases_df, tmp_path, baselines)

    assert len(postmortems) == 1
    pm = postmortems[0]
    assert pm.case_id == "re2ob_cartservice_cpu_1"
    assert pm.root_cause_service == "cartservice"
    assert pm.fault == "cpu"
    assert "cartservice" in pm.summary
    assert pm.symptom_fingerprint["top_metric_anomalies"][0]["service"] == "cartservice"
    assert pm.symptom_fingerprint["top_metric_anomalies"][0]["z_score"] > 10.0
