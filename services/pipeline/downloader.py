"""Idempotent downloader for phamquiluan/RCAEval Parquet artifacts from Hugging Face."""

from __future__ import annotations

import os
import shutil
from collections.abc import Callable
from dataclasses import dataclass, field
from pathlib import Path

from huggingface_hub import hf_hub_download

RCAEVAL_REPO_ID = "phamquiluan/RCAEval"
CASES_INDEX_FILENAME = "cases.parquet"
CASE_TELEMETRY_FILES: tuple[str, ...] = (
    "metrics.parquet",
    "logs.parquet",
    "traces.parquet",
)

FileFetcher = Callable[[str, Path], None]


@dataclass(frozen=True)
class DownloadSummary:
    """Aggregate result of downloading telemetry files for a batch of cases."""

    downloaded: int = 0
    skipped: int = 0
    failed: dict[str, str] = field(default_factory=dict)


def make_hf_fetcher(repo_id: str = RCAEVAL_REPO_ID) -> FileFetcher:
    """Create a Hugging Face dataset file fetcher writing atomically into `local_path`.

    Copies from the HF local cache rather than symlinking into `data/raw/` to avoid
    Windows symlink permission failures and keep `data/raw/` self-contained for DuckDB.
    """

    def _fetch(remote_path: str, local_path: Path) -> None:
        cached = Path(
            hf_hub_download(
                repo_id=repo_id,
                repo_type="dataset",
                filename=remote_path,
            )
        )
        local_path.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(cached, local_path)

    return _fetch


def _fetch_atomically(remote_path: str, local_path: Path, fetcher: FileFetcher) -> None:
    """Run `fetcher` against a `.part` temp file so aborted transfers never corrupt target paths."""
    local_path.parent.mkdir(parents=True, exist_ok=True)
    tmp_path = local_path.with_suffix(local_path.suffix + ".part")
    try:
        fetcher(remote_path, tmp_path)
        os.replace(tmp_path, local_path)
    except Exception:
        tmp_path.unlink(missing_ok=True)
        raise


def download_cases_index(
    raw_dir: Path,
    *,
    fetcher: FileFetcher | None = None,
    force: bool = False,
) -> Path:
    """Download the root `cases.parquet` catalog into `raw_dir/cases.parquet`."""
    target = raw_dir / CASES_INDEX_FILENAME
    if target.exists() and target.stat().st_size > 0 and not force:
        return target

    active_fetcher = fetcher or make_hf_fetcher()
    _fetch_atomically(CASES_INDEX_FILENAME, target, active_fetcher)
    return target


def download_case_files(
    case_ids: list[str],
    raw_dir: Path,
    *,
    fetcher: FileFetcher | None = None,
    force: bool = False,
    telemetry_files: tuple[str, ...] = CASE_TELEMETRY_FILES,
) -> DownloadSummary:
    """Download per-case telemetry Parquet files idempotently, recording failures per file."""
    active_fetcher = fetcher or make_hf_fetcher()
    downloaded = 0
    skipped = 0
    failed: dict[str, str] = {}

    for case_id in case_ids:
        for filename in telemetry_files:
            remote_path = f"{case_id}/{filename}"
            local_path = raw_dir / case_id / filename

            if local_path.exists() and local_path.stat().st_size > 0 and not force:
                skipped += 1
                continue

            try:
                _fetch_atomically(remote_path, local_path, active_fetcher)
                downloaded += 1
            except Exception as exc:
                failed[remote_path] = str(exc)

    return DownloadSummary(downloaded=downloaded, skipped=skipped, failed=failed)
