"""Seam tests for baseline evaluation JSON extraction and deterministic RCA scoring."""

import pytest

from evals.baseline_rag_eval import extract_json_object, score_prediction


@pytest.mark.unit
def test_extract_json_object_handles_markdown_fences_and_noise() -> None:
    raw = 'Here is my analysis:\n```json\n{"top_services": ["cartservice"], "fault": "cpu"}\n```'

    parsed = extract_json_object(raw)

    assert parsed["top_services"] == ["cartservice"]
    assert parsed["fault"] == "cpu"


@pytest.mark.unit
def test_score_prediction_computes_top1_top3_fault_and_mrr() -> None:
    top1, top3, fault_ok, rr = score_prediction(
        ["frontend", "cartservice", "checkoutservice"],
        "cpu",
        gt_service="cartservice",
        gt_fault="cpu",
    )

    assert top1 is False
    assert top3 is True
    assert fault_ok is True
    assert rr == pytest.approx(0.5)
