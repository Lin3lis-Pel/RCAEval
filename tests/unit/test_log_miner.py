"""Seam tests for Drain3 log template mining and error-rate scoring."""

import pandas as pd
import pytest

from packages.rag.log_miner import mine_log_templates


@pytest.mark.unit
def test_mine_log_templates_collapses_variable_tokens_and_tracks_error_rates() -> None:
    logs_df = pd.DataFrame(
        [
            {
                "timestamp": 1705353846,
                "container_name": "checkoutservice",
                "message": "order 1001 placed from 10.0.0.12 in 42ms",
            },
            {
                "timestamp": 1705353847,
                "container_name": "checkoutservice",
                "message": "order 2049 placed from 10.0.0.99 in 38ms",
            },
            {
                "timestamp": 1705353848,
                "container_name": "checkoutservice",
                "message": "order 3099 placed from 10.0.1.5 in 41ms",
            },
            {
                "timestamp": 1705353900,
                "container_name": "checkoutservice",
                "message": "ERROR rpc call to cartservice failed: DeadlineExceeded after 5001ms",
            },
            {
                "timestamp": 1705353901,
                "container_name": "checkoutservice",
                "message": "ERROR rpc call to cartservice failed: DeadlineExceeded after 5009ms",
            },
            {
                "timestamp": 1705353902,
                "container_name": "cartservice",
                "message": "Exception: Redis connection refused on 10.0.2.8:6379",
            },
        ]
    )

    templates = mine_log_templates(logs_df, system="ob")

    by_service: dict[str, list[str]] = {}
    for t in templates:
        by_service.setdefault(t.service, []).append(t.template_text)

    assert len(by_service["checkoutservice"]) == 2
    assert len(by_service["cartservice"]) == 1

    checkout_counts = sorted(
        (t.sample_count, t.error_rate) for t in templates if t.service == "checkoutservice"
    )
    assert checkout_counts == [(2, 1.0), (3, 0.0)]

    cart_template = next(t for t in templates if t.service == "cartservice")
    assert cart_template.system == "ob"
    assert cart_template.sample_count == 1
    assert cart_template.error_rate == 1.0
    assert "<IP>" in cart_template.template_text or "<*>" in cart_template.template_text


@pytest.mark.unit
def test_mine_log_templates_flags_warning_messages_in_error_rate() -> None:
    logs_df = pd.DataFrame(
        [
            {
                "timestamp": 1705353900,
                "container_name": "ts-route-service",
                "message": "WARN connection pool nearing limit: 95 active",
            },
            {
                "timestamp": 1705353901,
                "container_name": "ts-route-service",
                "message": "WARN connection pool nearing limit: 99 active",
            },
        ]
    )

    templates = mine_log_templates(logs_df, system="tt")

    assert len(templates) == 1
    assert templates[0].sample_count == 2
    assert templates[0].error_rate == 1.0


@pytest.mark.unit
def test_mine_log_templates_returns_empty_list_for_empty_dataframe() -> None:
    empty_df = pd.DataFrame(columns=["timestamp", "container_name", "message"])

    assert mine_log_templates(empty_df, system="tt") == []


@pytest.mark.unit
def test_is_error_log_ignores_millisecond_503_timestamps_but_matches_http_503() -> None:
    from packages.rag.log_miner import is_error_log

    assert (
        is_error_log("2024-06-11 17:17:10.503  INFO 1 --- [main] o.s.b.SpringApplication : ok")
        is False
    )
    assert is_error_log("2024-06-11 17:17:10.500  DEBUG processing request id=12") is False
    assert is_error_log('10.244.0.1 - "POST /api/v1/users/login HTTP/1.1" 503 197') is True
    assert is_error_log("upstream returned status=502 bad gateway") is True
