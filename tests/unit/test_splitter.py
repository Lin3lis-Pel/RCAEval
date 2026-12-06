"""Seam tests for deterministic stratified 80/20 splitting of RCAEval cases."""

from pathlib import Path

import pandas as pd
import pytest

from packages.common.schemas import DatasetProfile
from services.pipeline.splitter import build_split_manifest, load_manifest, save_manifest


def _make_cases_df(per_stratum: int = 5) -> pd.DataFrame:
    """Build a realistic multi-suite RCAEval index fixture across RE1, RE2, and RE3."""
    rows: list[dict[str, object]] = []
    # RE1 rows are metrics-only and must be excluded from multi-modal splits.
    for i in range(6):
        rows.append(
            {
                "case": f"re1_ob_cpu_{i}",
                "suite": "RE1",
                "system": "online-boutique",
                "fault": "cpu",
                "has_logs": False,
                "has_traces": False,
            }
        )

    strata = [
        ("RE2", "online-boutique", "cpu"),
        ("RE2", "online-boutique", "mem"),
        ("RE2", "sock-shop", "delay"),
        ("RE2", "train-ticket", "loss"),
        ("RE3", "online-boutique", "f1"),
        ("RE3", "sock-shop", "f2"),
    ]
    for suite, system, fault in strata:
        for i in range(per_stratum):
            rows.append(
                {
                    "case": f"{suite.lower()}_{system}_{fault}_{i}",
                    "suite": suite,
                    "system": system,
                    "fault": fault,
                    "has_logs": True,
                    "has_traces": True,
                }
            )
    return pd.DataFrame(rows)


@pytest.mark.unit
def test_build_split_manifest_excludes_re1_and_enforces_80_20_ratio() -> None:
    df = _make_cases_df(per_stratum=5)  # 30 multi-modal rows across 6 strata

    manifest = build_split_manifest(df, profile=DatasetProfile.FULL, seed=42)

    all_selected = set(manifest.train_cases) | set(manifest.test_cases)
    assert len(all_selected) == 30
    assert not any(case_id.startswith("re1_") for case_id in all_selected)
    assert len(manifest.train_cases) == 24
    assert len(manifest.test_cases) == 6
    assert set(manifest.train_cases).isdisjoint(set(manifest.test_cases))


@pytest.mark.unit
def test_build_split_manifest_stratifies_across_system_and_fault_deterministically() -> None:
    df = _make_cases_df(per_stratum=5)

    first = build_split_manifest(df, profile=DatasetProfile.FULL, seed=42)
    second = build_split_manifest(df, profile=DatasetProfile.FULL, seed=42)

    assert first == second

    # Every (system, fault) stratum with >= 2 cases must appear in both train and test splits.
    lookup = df.set_index("case")[["system", "fault"]].to_dict("index")
    train_strata = {(lookup[c]["system"], lookup[c]["fault"]) for c in first.train_cases}
    test_strata = {(lookup[c]["system"], lookup[c]["fault"]) for c in first.test_cases}
    assert train_strata == test_strata
    assert len(test_strata) == 6


@pytest.mark.unit
def test_build_split_manifest_dev_profile_caps_total_cases_preserving_strata() -> None:
    df = _make_cases_df(per_stratum=20)  # 120 multi-modal cases

    manifest = build_split_manifest(df, profile=DatasetProfile.DEV, seed=42, dev_max_cases=30)

    total = len(manifest.train_cases) + len(manifest.test_cases)
    assert total == 30
    assert len(manifest.test_cases) == 6
    assert len(manifest.train_cases) == 24


@pytest.mark.unit
def test_build_split_manifest_dev_profile_preserves_re3_in_test_split_under_imbalance() -> None:
    """Mirrors real RCAEval proportions (large RE2 strata + smaller RE3 strata)."""
    rows: list[dict[str, object]] = []
    for system in ("ob", "tt"):
        for fault in ("cpu", "delay", "disk", "loss", "mem", "socket"):
            for i in range(15):
                rows.append(
                    {
                        "case": f"re2{system}_svc_{fault}_{i}",
                        "suite": "RE2",
                        "system": system,
                        "fault": fault,
                        "has_logs": True,
                        "has_traces": True,
                    }
                )
        for fault in ("f1", "f2", "f3", "f4", "f5"):
            for i in range(6):
                rows.append(
                    {
                        "case": f"re3{system}_svc_{fault}_{i}",
                        "suite": "RE3",
                        "system": system,
                        "fault": fault,
                        "has_logs": True,
                        "has_traces": True,
                    }
                )

    manifest = build_split_manifest(
        pd.DataFrame(rows), profile=DatasetProfile.DEV, seed=42, dev_max_cases=50
    )

    assert len(manifest.train_cases) == 40
    assert len(manifest.test_cases) == 10
    re2_test = [c for c in manifest.test_cases if c.startswith("re2")]
    re3_test = [c for c in manifest.test_cases if c.startswith("re3")]
    assert len(re2_test) >= 1
    assert len(re3_test) >= 2


@pytest.mark.unit
def test_manifest_round_trips_json_on_disk(tmp_path: Path) -> None:
    df = _make_cases_df(per_stratum=5)
    manifest = build_split_manifest(df, profile=DatasetProfile.DEV, seed=7)
    target = tmp_path / "manifests" / "split_manifest.json"

    save_manifest(manifest, target)
    reloaded = load_manifest(target)

    assert reloaded == manifest
