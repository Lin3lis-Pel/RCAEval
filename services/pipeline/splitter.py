"""Deterministic stratified 80/20 splitting for multi-modal RCAEval cases."""

from __future__ import annotations

import math
import random
from pathlib import Path

import pandas as pd

from packages.common.schemas import DatasetProfile, SplitManifest

REQUIRED_COLUMNS: frozenset[str] = frozenset({"case", "system", "fault", "has_logs", "has_traces"})
DEFAULT_DEV_MAX_CASES = 50
DEFAULT_TEST_RATIO = 0.20


def _allocate_counts(
    sizes: dict[tuple[str, str], int], target_total: int
) -> dict[tuple[str, str], int]:
    """Allocate `target_total` items across strata using largest-remainder apportionment.

    Guarantees at least 1 item per stratum whenever `target_total >= len(sizes)` so small
    fault categories (such as RE3 code-level bugs) remain represented in dev profiles.
    """
    total_available = sum(sizes.values())
    if target_total >= total_available:
        return dict(sizes)

    strata = sorted(sizes)
    allocated: dict[tuple[str, str], int] = {k: 0 for k in strata}

    # Reserve 1 slot per stratum first when budget allows full stratum coverage.
    remaining = target_total
    if target_total >= len(strata):
        for key in strata:
            allocated[key] = 1
            remaining -= 1

    if remaining <= 0:
        return allocated

    capacities = {k: sizes[k] - allocated[k] for k in strata}
    cap_total = sum(capacities.values())
    if cap_total == 0:
        return allocated

    raw_shares = {k: (capacities[k] / cap_total) * remaining for k in strata}
    floors = {k: min(capacities[k], math.floor(raw_shares[k])) for k in strata}
    for key in strata:
        allocated[key] += floors[key]

    leftover = target_total - sum(allocated.values())
    if leftover > 0:
        remainders = sorted(
            strata,
            key=lambda k: (-(raw_shares[k] - floors[k]), k),
        )
        for key in remainders:
            if leftover == 0:
                break
            if allocated[key] < sizes[key]:
                allocated[key] += 1
                leftover -= 1

    return allocated


def build_split_manifest(
    cases_df: pd.DataFrame,
    profile: DatasetProfile = DatasetProfile.DEV,
    *,
    seed: int = 42,
    test_ratio: float = DEFAULT_TEST_RATIO,
    dev_max_cases: int = DEFAULT_DEV_MAX_CASES,
) -> SplitManifest:
    """Build a deterministic, zero-leakage stratified 80/20 split over RE2+RE3 cases.

    Filters strictly to multi-modal incidents (`has_logs` and `has_traces`) because metrics-only
    RE1 cases cannot exercise log template mining or trace call-graph tools.
    """
    missing = REQUIRED_COLUMNS - set(cases_df.columns)
    if missing:
        raise ValueError(f"cases_df missing required columns: {sorted(missing)}")
    if not (0.0 < test_ratio < 1.0):
        raise ValueError(f"test_ratio must be strictly between 0 and 1, got {test_ratio}")

    multimodal = cases_df[cases_df["has_logs"].astype(bool) & cases_df["has_traces"].astype(bool)]
    if multimodal.empty:
        raise ValueError("No multi-modal cases (has_logs & has_traces) found in cases_df")

    rng = random.Random(seed)
    grouped: dict[tuple[str, str], list[str]] = {}
    for (system, fault), group in multimodal.groupby(["system", "fault"], sort=True):
        case_ids = sorted(str(c) for c in group["case"].tolist())
        rng.shuffle(case_ids)
        grouped[(str(system), str(fault))] = case_ids

    if profile == DatasetProfile.DEV:
        sizes = {k: len(v) for k, v in grouped.items()}
        quotas = _allocate_counts(sizes, min(dev_max_cases, sum(sizes.values())))
        selected_by_stratum = {k: grouped[k][: quotas[k]] for k in sorted(grouped) if quotas[k] > 0}
    else:
        selected_by_stratum = grouped

    total_selected = sum(len(v) for v in selected_by_stratum.values())
    if total_selected < 2:
        raise ValueError("At least 2 multi-modal cases are required to create a train/test split")

    target_test = max(1, min(total_selected - 1, round(total_selected * test_ratio)))

    # Allocate test slots across strata with >= 2 cases first so no stratum is emptied from train.
    eligible_for_test = {k: len(v) - 1 for k, v in selected_by_stratum.items() if len(v) >= 2}
    test_quotas: dict[tuple[str, str], int] = {k: 0 for k in selected_by_stratum}

    if sum(eligible_for_test.values()) >= target_test and eligible_for_test:
        allocated_test = _allocate_counts(eligible_for_test, target_test)
        test_quotas.update(allocated_test)
    else:
        # Fallback when almost all strata contain only a single case in tiny dev subsets.
        for key, cap in eligible_for_test.items():
            test_quotas[key] = cap
        remaining = target_test - sum(test_quotas.values())
        singles = [k for k in sorted(selected_by_stratum) if len(selected_by_stratum[k]) == 1]
        for key in singles[:remaining]:
            test_quotas[key] = 1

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
