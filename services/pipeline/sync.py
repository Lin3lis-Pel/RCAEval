"""Dataset sync workflow coordinating catalog download, 80/20 splitting, and case fetch."""

from __future__ import annotations

from pathlib import Path

import duckdb
import structlog

from packages.common.schemas import DatasetProfile
from services.pipeline.downloader import download_case_files, download_cases_index
from services.pipeline.splitter import (
    DEFAULT_DEV_MAX_CASES,
    build_split_manifest,
    save_manifest,
)

logger = structlog.get_logger(__name__)


def sync_dataset(
    *,
    profile: DatasetProfile,
    data_dir: Path,
    seed: int = 42,
    dev_max_cases: int = DEFAULT_DEV_MAX_CASES,
    force: bool = False,
) -> Path:
    """Download `cases.parquet`, build the 80/20 split manifest, and fetch selected case files."""
    raw_dir = data_dir / "raw"
    manifest_path = data_dir / "manifests" / "split_manifest.json"

    index_path = download_cases_index(raw_dir, force=force)
    cases_df = duckdb.read_parquet(index_path.as_posix()).df()

    manifest = build_split_manifest(
        cases_df,
        profile=profile,
        seed=seed,
        dev_max_cases=dev_max_cases,
    )
    save_manifest(manifest, manifest_path)

    selected_cases = sorted(set(manifest.train_cases) | set(manifest.test_cases))
    summary = download_case_files(selected_cases, raw_dir, force=force)

    logger.info(
        "dataset_sync_complete",
        profile=profile.value,
        train_cases=len(manifest.train_cases),
        test_cases=len(manifest.test_cases),
        files_downloaded=summary.downloaded,
        files_skipped=summary.skipped,
        files_failed=len(summary.failed),
        manifest_path=str(manifest_path),
    )

    if summary.failed:
        raise RuntimeError(
            f"Failed to download {len(summary.failed)} files: {list(summary.failed)[:5]}"
        )
    return manifest_path
