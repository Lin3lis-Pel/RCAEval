"""Seam tests for idempotent Hugging Face Parquet downloading."""

from pathlib import Path

import pytest

from services.pipeline.downloader import download_case_files, download_cases_index


@pytest.mark.unit
def test_download_cases_index_fetches_once_and_skips_existing(tmp_path: Path) -> None:
    calls: list[str] = []

    def fake_fetcher(remote_path: str, local_path: Path) -> None:
        calls.append(remote_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(b"PAR1-index")

    first_path = download_cases_index(tmp_path, fetcher=fake_fetcher)
    second_path = download_cases_index(tmp_path, fetcher=fake_fetcher)

    assert first_path == tmp_path / "cases.parquet"
    assert second_path == first_path
    assert first_path.read_bytes() == b"PAR1-index"
    assert calls == ["cases.parquet"]


@pytest.mark.unit
def test_download_case_files_downloads_all_telemetry_parquets_idempotently(tmp_path: Path) -> None:
    fetched: list[str] = []

    def fake_fetcher(remote_path: str, local_path: Path) -> None:
        fetched.append(remote_path)
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(b"PAR1-data")

    first = download_case_files(
        ["re2ob_checkoutservice_cpu_1", "re3ob_adservice_f3_1"],
        tmp_path,
        fetcher=fake_fetcher,
    )
    second = download_case_files(
        ["re2ob_checkoutservice_cpu_1", "re3ob_adservice_f3_1"],
        tmp_path,
        fetcher=fake_fetcher,
    )

    assert first.downloaded == 6
    assert first.skipped == 0
    assert first.failed == {}
    assert second.downloaded == 0
    assert second.skipped == 6
    assert fetched == [
        "re2ob_checkoutservice_cpu_1/metrics.parquet",
        "re2ob_checkoutservice_cpu_1/logs.parquet",
        "re2ob_checkoutservice_cpu_1/traces.parquet",
        "re3ob_adservice_f3_1/metrics.parquet",
        "re3ob_adservice_f3_1/logs.parquet",
        "re3ob_adservice_f3_1/traces.parquet",
    ]


@pytest.mark.unit
def test_download_case_files_records_failures_without_leaving_partial_files(tmp_path: Path) -> None:
    def flaky_fetcher(remote_path: str, local_path: Path) -> None:
        if remote_path.endswith("logs.parquet"):
            raise RuntimeError("simulated network reset")
        local_path.parent.mkdir(parents=True, exist_ok=True)
        local_path.write_bytes(b"PAR1-ok")

    summary = download_case_files(["re2ob_cart_cpu_1"], tmp_path, fetcher=flaky_fetcher)

    assert summary.downloaded == 2
    assert "re2ob_cart_cpu_1/logs.parquet" in summary.failed
    assert not (tmp_path / "re2ob_cart_cpu_1" / "logs.parquet").exists()
