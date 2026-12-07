"""Shared RAG document and anomaly record models owned by `packages.rag`."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
from typing import Any


@dataclass(frozen=True)
class MetricAnomaly:
    """Typed metric deviation summary included in historical postmortem fingerprints."""

    service: str
    metric: str
    peak: float
    baseline_mean: float
    z_score: float

    def to_dict(self) -> dict[str, Any]:
        return asdict(self)


@dataclass(frozen=True)
class KBDocumentRecord:
    """Curated SRE runbook or service topology document ready for hybrid indexing."""

    doc_id: str
    source_path: str
    doc_type: str
    system: str | None
    fault_category: str | None
    title: str
    content: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class PostmortemRecord:
    """Structured historical incident memory card built strictly from `manifest.train_cases`."""

    case_id: str
    system: str
    root_cause_service: str
    fault: str
    fault_description: str
    summary: str
    symptom_fingerprint: dict[str, Any]
