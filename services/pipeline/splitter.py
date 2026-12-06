"""Deterministic stratified 80/20 splitting for multi-modal RCAEval cases."""

from __future__ import annotations

import math
import random
from pathlib import Path
from typing import NamedTuple, TypeVar

import pandas as pd

from packages.common.schemas import DatasetProfile, SplitManifest

REQUIRED_COLUMNS: frozenset[str] = frozenset(
    {"case", "suite", "system", "fault", "has_logs", "has_traces"}
)
DEFAULT_DEV_MAX_CASES = 50
TEST_RATIO = 0.20

_K = TypeVar("_K", bound=tuple[str, ...] | str)


class StratumKey(NamedTuple):
    """Stratification bucket combining benchmark suite, microservice system, and fault type."""

    suite: str
    system: str
    fault: str


def _allocate_counts(sizes: dict[_K, int], target_total: int) -> dict[_K, int]:
    """Allocate `target_total` items across buckets using largest-remainder apportionment.

    Guarantees at least 1 item per bucket whenever `target_total >= len(sizes)` so smaller
    fault categories (such as RE3 code-level bugs) remain represented in dev profiles.
    """
    total_available = sum(sizes.values())
    if target_total >= total_available:
        return dict(sizes)

    keys = sorted(sizes)
    allocated: dict[_K, int] = {k: 0 for k in keys}

    remaining = target_total
    if target_total >= len(keys):
        for key in keys:
            allocated[key] = 1
            remaining -= 1

    if remaining <= 0:
        return allocated

    capacities = {k: sizes[k] - allocated[k] for k in keys}
    cap_total = sum(capacities.values())
    if cap_total == 0:
        return allocated

    raw_shares = {k: (capacities[k] / cap_total) * remaining for k in keys}
    floors = {k: min(capacities[k], math.floor(raw_shares[k])) for k in keys}
    for key in keys:
        allocated[key] += floors[key]

    leftover = target_total - sum(allocated.values())
    if leftover > 0:
        remainders = sorted(
            keys,
            key=lambda k: (-(raw_shares[k] - floors[k]), k),
        )
        for key in remainders:
            if leftover == 0:
                break
            if allocated[key] < sizes[key]:
                allocated[key] += 1
                leftover -= 1

    return allocated


def _allocate_test_quotas(
    selected_by_stratum: dict[StratumKey, list[str]],
    target_test: int,
) -> dict[StratumKey, int]:
    """Allocate held-out test slots proportionally by suite first, then by stratum.

    Allocating at the suite level first prevents larger RE2 strata from consuming every
    test slot in small dev subsets and starving RE3 code-level fault evaluation.
    """
    test_quotas: dict[StratumKey, int] = {k: 0 for k in selected_by_stratum}

    suites = sorted({k.suite for k in selected_by_stratum})
    suite_totals = {
        suite: sum(len(v) for k, v in selected_by_stratum.items() if k.suite == suite)
        for suite in suites
    }
    suite_test_targets = _allocate_counts(suite_totals, target_test)

    unassigned = 0
    for suite in suites:
        suite_target = suite_test_targets[suite]
        suite_strata = {k: v for k, v in selected_by_stratum.items() if k.suite == suite}
        eligible = {k: len(v) - 1 for k, v in suite_strata.items() if len(v) >= 2}

        if sum(eligible.values()) >= suite_target and eligible:
            allocated = _allocate_counts(eligible, suite_target)
            test_quotas.update(allocated)
        else:
            for key, cap in eligible.items():
                test_quotas[key] = cap
            still_needed = suite_target - sum(eligible.values())
            singles = [k for k in sorted(suite_strata) if len(suite_strata[k]) == 1]
            for key in singles[:still_needed]:
                test_quotas[key] = 1
                still_needed -= 1
            unassigned += still_needed

    if unassigned > 0:
        for key in sorted(selected_by_stratum):
            if unassigned == 0:
                break
            headroom = len(selected_by_stratum[key]) - test_quotas[key] - 1
            if headroom > 0:
                take = min(headroom, unassigned)
                test_quotas[key] += take
                unassigned -= take

    return test_quotas


def build_split_manifest(
    cases_df: pd.DataFrame,
    profile: DatasetProfile = DatasetProfile.DEV,
    *,
    seed: int = 42,
    dev_max_cases: int = DEFAULT_DEV_MAX_CASES,
) -> SplitManifest:
    """Build a deterministic, zero-leakage stratified 80/20 split over RE2+RE3 cases.

    Filters strictly to multi-modal incidents (`has_logs` and `has_traces`) because metrics-only
    RE1 cases cannot exercise log template mining or trace call-graph tools.
    """
    missing = REQUIRED_COLUMNS - set(cases_df.columns)
    if missing:
        raise ValueError(f"cases_df missing required columns: {sorted(missing)}")

    multimodal = cases_df[cases_df["has_logs"].astype(bool) & cases_df["has_traces"].astype(bool)]
    if multimodal.empty:
        raise ValueError("No multi-modal cases (has_logs & has_traces) found in cases_df")

    rng = random.Random(seed)
    grouped: dict[StratumKey, list[str]] = {}
    for (suite, system, fault), group in multimodal.groupby(
        ["suite", "system", "fault"], sort=True
    ):
        case_ids = sorted(str(c) for c in group["case"].tolist())
        rng.shuffle(case_ids)
        grouped[StratumKey(str(suite), str(system), str(fault))] = case_ids

    if profile == DatasetProfile.DEV:
        sizes = {k: len(v) for k, v in grouped.items()}
        quotas = _allocate_counts(sizes, min(dev_max_cases, sum(sizes.values())))
        selected_by_stratum = {k: grouped[k][: quotas[k]] for k in sorted(grouped) if quotas[k] > 0}
    else:
        selected_by_stratum = grouped

    total_selected = sum(len(v) for v in selected_by_stratum.values())
    if total_selected < 2:
        raise ValueError("At least 2 multi-modal cases are required to create a train/test split")

    target_test = max(1, min(total_selected - 1, round(total_selected * TEST_RATIO)))
    test_quotas = _allocate_test_quotas(selected_by_stratum, target_test)

    train_cases: list[str] = []
    test_cases: list[str] = []
    for key in sorted(selected_by_stratum):
        cases = selected_by_stratum[key]
        n_test = test_quotas[key]
        test_cases.extend(cases[:n_test])
        train_cases.extend(cases[n_test:])

    return SplitManifest(
        profile=profile,
        seed=seed,
        train_cases=sorted(train_cases),
        test_cases=sorted(test_cases),
    )


def save_manifest(manifest: SplitManifest, path: Path) -> Path:
    """Persist a validated SplitManifest as formatted JSON."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(manifest.model_dump_json(indent=2) + "\n", encoding="utf-8")
    return path


def load_manifest(path: Path) -> SplitManifest:
    """Load and re-validate a SplitManifest from disk."""
    return SplitManifest.model_validate_json(path.read_text(encoding="utf-8"))
