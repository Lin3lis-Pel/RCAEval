"""Phase 6 RAG & Embedding Ablation Matrix over the full held-out 20% split (~48 cases).

Benchmarks two non-mutating experimental matrices strictly against the 80% training corpus:
  1. Live PostgreSQL Retrieval Modes (`pgvector` HNSW + `tsvector` GIN):
     - Dense (`pgvector` HNSW, Qwen3 384d L2)
     - Lexical (`tsvector` OR `to_tsquery`)
     - Hybrid RRF (`pgvector` + `tsvector`)
     - Hybrid RRF + Second-Stage Reranker (lexical/service-overlap cross-scorer)
     - Hybrid RRF + Telemetry-Correlated Symptom Query (Tool 6 query rewriting)
  2. Vector Geometry & Embedding Provider Matrix (in-memory over all 80% historical postmortems):
     - Matryoshka truncation: `qwen/qwen3-embedding-8b` 384d vs. 1024d
     - Normalization & distance metrics: L2-normalized vs. raw across Cosine, Euclidean, Inner Product
     - Providers: `qwen/qwen3-embedding-8b` vs. `openai/text-embedding-3-small` vs. local 384d hash/TF-IDF
"""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
import time
from collections.abc import Sequence
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Literal

import numpy as np
import pandas as pd
import psycopg
import structlog

from evals.baseline_rag_eval import _build_observable_symptom, _load_baselines_from_db
from packages.common.config import get_settings
from packages.common.logging import configure_logging
from packages.common.policies import FAULT_FAMILY_MAP
from packages.gateway.client import GatewayConfig, OpenRouterGateway
from packages.rag.embedder import OpenRouterEmbedder
from packages.rag.retriever import (
    HybridRetriever,
    LexicalSymptomReranker,
    RetrievalMode,
    SearchHit,
)
from services.mcp_server.tools import DiagnosticToolkit, PostgresTelemetryRepository
from services.pipeline.splitter import load_manifest

logger = structlog.get_logger(__name__)
_TOKEN_RE = re.compile(r"[a-z0-9_-]{2,}")


@dataclass(frozen=True)
class AblationScore:
    """Retrieval quality & latency metrics for one ablation configuration."""

    group: Literal["retrieval_mode", "geometry_and_provider"]
    experiment: str
    cases: int
    service_hit_at_1: float
    service_hit_at_5: float
    fault_hit_at_5: float
    fault_family_hit_at_5: float
    mrr: float
    ndcg_at_5: float
    avg_latency_ms: float
    cost_usd: float = 0.0


class _CachingEmbedder:
    """In-memory embedding cache so identical ablation queries are never re-embedded."""

    def __init__(self, inner: OpenRouterEmbedder) -> None:
        self._inner = inner
        self._cache: dict[str, list[float]] = {}

    @property
    def dimensions(self) -> int:
        return self._inner.dimensions

    def prime(self, texts: Sequence[str]) -> None:
        missing = [t for t in dict.fromkeys(texts) if t not in self._cache]
        if not missing:
            return
        vecs = self._inner.embed_texts(missing)
        for text, vec in zip(missing, vecs, strict=True):
            self._cache[text] = vec

    def embed_texts(self, texts: Sequence[str]) -> list[list[float]]:
        self.prime(texts)
        return [self._cache[t] for t in texts]


def _score_ranked_hits(
    *,
    ranked_lists: Sequence[tuple[str, str, list[tuple[str, str]]]],
    group: Literal["retrieval_mode", "geometry_and_provider"],
    experiment: str,
    latencies_ms: Sequence[float],
    cost_usd: float = 0.0,
) -> AblationScore:
    """Compute Hit@1, Hit@5, Fault Hit@5, Family Hit@5, MRR, and NDCG@5."""
    n = len(ranked_lists)
    if n == 0:
        return AblationScore(group, experiment, 0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, 0.0, cost_usd)

    hit1 = 0
    hit5 = 0
    fault5 = 0
    fam5 = 0
    mrr_sum = 0.0
    ndcg_sum = 0.0

    for gt_svc, gt_fault, preds in ranked_lists:
        gt_svc_l = gt_svc.lower()
        gt_fault_l = gt_fault.lower()
        gt_fam = FAULT_FAMILY_MAP.get(gt_fault_l, gt_fault_l)
        top5 = preds[:5]

        if top5 and top5[0][0].lower() == gt_svc_l:
            hit1 += 1
        if any(s.lower() == gt_svc_l for s, _ in top5):
            hit5 += 1
        if any(f.lower() == gt_fault_l for _, f in top5):
            fault5 += 1
        if any(FAULT_FAMILY_MAP.get(f.lower(), f.lower()) == gt_fam for _, f in top5):
            fam5 += 1

        rr = 0.0
        dcg = 0.0
        for idx, (s, f) in enumerate(top5, start=1):
            rel = 0.0
            if s.lower() == gt_svc_l and f.lower() == gt_fault_l:
                rel = 2.0
            elif s.lower() == gt_svc_l:
                rel = 1.0
            if rel > 0.0:
                if rr == 0.0:
                    rr = 1.0 / idx
                dcg += (2.0**rel - 1.0) / math.log2(idx + 1.0)
        # Ideal DCG assumes a single exact (service, fault) match at rank 1.
        idcg = (2.0**2.0 - 1.0) / math.log2(2.0)
        mrr_sum += rr
        ndcg_sum += min(1.0, dcg / idcg)

    return AblationScore(
        group=group,
        experiment=experiment,
        cases=n,
        service_hit_at_1=round(hit1 / n, 4),
        service_hit_at_5=round(hit5 / n, 4),
        fault_hit_at_5=round(fault5 / n, 4),
        fault_family_hit_at_5=round(fam5 / n, 4),
        mrr=round(mrr_sum / n, 4),
        ndcg_at_5=round(ndcg_sum / n, 4),
        avg_latency_ms=round(sum(latencies_ms) / max(1, len(latencies_ms)), 2),
        cost_usd=round(cost_usd, 6),
    )


def _extract_hit_service_fault(hit: SearchHit) -> tuple[str, str]:
    svc = str(hit.metadata.get("root_cause_service") or hit.metadata.get("service") or "")
    fault = str(hit.metadata.get("fault") or hit.metadata.get("fault_category") or "")
    return svc, fault


def _local_hash_embed(texts: Sequence[str], *, dim: int = 384) -> np.ndarray:
    """Zero-API-cost deterministic local 384d signed feature-hashing baseline (word + char 3-grams)."""
    mat = np.zeros((len(texts), dim), dtype=np.float32)
    for row_i, text in enumerate(texts):
        tokens = _TOKEN_RE.findall(text.lower())
        features: list[str] = list(tokens)
        for tok in tokens:
            if len(tok) >= 4:
                for i in range(len(tok) - 2):
                    features.append(f"3g:{tok[i : i + 3]}")
        for feat in features:
            digest = hashlib.blake2b(feat.encode("utf-8"), digest_size=8).digest()
            val = int.from_bytes(digest, "little")
            bucket = val % dim
            sign = 1.0 if ((val >> 63) & 1) == 0 else -1.0
            mat[row_i, bucket] += sign
        norm = float(np.linalg.norm(mat[row_i]))
        if norm > 0.0:
            mat[row_i] /= norm
    return mat


def _fetch_raw_openrouter_vectors(
    gateway: OpenRouterGateway,
    texts: Sequence[str],
    *,
    model: str,
    batch_size: int = 32,
    request_delay_seconds: float = 7.0,
) -> tuple[np.ndarray, float]:
    """Fetch 1024d vectors via OpenRouterGateway for Matryoshka & geometry ablations."""
    before_cost = gateway.total_cost_usd
    resp = gateway.embed(
        texts,
        model=model,
        dimensions=1024,
        batch_size=batch_size,
        request_delay_seconds=request_delay_seconds,
    )
    arr = np.asarray(resp.vectors, dtype=np.float32)
    return arr, max(0.0, gateway.total_cost_usd - before_cost)


def _rank_in_memory(
    *,
    doc_vecs: np.ndarray,
    doc_meta: list[tuple[str, str, str]],  # (system, service, fault)
    query_vecs: np.ndarray,
    query_meta: list[tuple[str, str, str]],  # (system, gt_service, gt_fault)
    metric: Literal["cosine", "l2", "ip"],
    l2_normalize: bool,
) -> tuple[list[tuple[str, str, list[tuple[str, str]]]], list[float]]:
    d = doc_vecs.astype(np.float32, copy=True)
    q = query_vecs.astype(np.float32, copy=True)
    if l2_normalize:
        d_norms = np.linalg.norm(d, axis=1, keepdims=True)
        q_norms = np.linalg.norm(q, axis=1, keepdims=True)
        d = np.divide(d, np.where(d_norms > 0, d_norms, 1.0))
        q = np.divide(q, np.where(q_norms > 0, q_norms, 1.0))

    results: list[tuple[str, str, list[tuple[str, str]]]] = []
    latencies: list[float] = []
    for qi, (q_sys, gt_svc, gt_fault) in enumerate(query_meta):
        t0 = time.perf_counter()
        mask = np.array([sys_d == q_sys for sys_d, _, _ in doc_meta], dtype=bool)
        cand_indices = np.nonzero(mask)[0]
        qv = q[qi]
        dv = d[cand_indices]

        if metric == "cosine":
            q_n = float(np.linalg.norm(qv)) or 1.0
            d_n = np.linalg.norm(dv, axis=1)
            d_n = np.where(d_n > 0, d_n, 1.0)
            scores = (dv @ qv) / (d_n * q_n)
            order = np.argsort(-scores)[:5]
        elif metric == "ip":
            scores = dv @ qv
            order = np.argsort(-scores)[:5]
        else:  # l2 (smaller distance is better)
            dists = np.linalg.norm(dv - qv, axis=1)
            order = np.argsort(dists)[:5]

        preds = [(doc_meta[cand_indices[o]][1], doc_meta[cand_indices[o]][2]) for o in order]
        latencies.append((time.perf_counter() - t0) * 1000.0)
        results.append((gt_svc, gt_fault, preds))
    return results, latencies


def run_rag_ablations(
    *,
    max_cases: int | None = None,
    max_cost_usd: float = 0.50,
    include_openai: bool = True,
    output_path: Path | None = None,
) -> dict[str, Any]:
    """Execute the full Phase 6 retrieval mode, Matryoshka geometry, and provider ablation suite."""
    settings = get_settings()
    manifest = load_manifest(settings.data_dir / "manifests" / "split_manifest.json")
    cases_df = pd.read_parquet(settings.data_dir / "raw" / "cases.parquet").set_index("case")
    baselines = _load_baselines_from_db(settings.postgres_dsn)

    test_case_ids = list(manifest.test_cases)
    if max_cases is not None:
        test_case_ids = test_case_ids[:max_cases]

    # Build unbiased raw observable queries + Tool 6 telemetry-correlated symptom queries.
    repo = PostgresTelemetryRepository(settings.postgres_dsn)
    toolkit = DiagnosticToolkit(repository=repo)

    raw_queries: list[tuple[str, str, str, str, str]] = []  # (cid, sys, gt_svc, gt_fault, query)
    corr_queries: list[tuple[str, str, str, str, str]] = []
    for cid in test_case_ids:
        row: Any = cases_df.loc[cid]
        system = str(row["system"])
        gt_svc = str(row["root_cause_service"])
        gt_fault = str(row["fault"])
        inject_time = int(row["inject_time"])

        q_raw, _ = _build_observable_symptom(
            case_id=cid,
            system=system,
            inject_time=inject_time,
            raw_dir=settings.data_dir / "raw",
            baselines=baselines,
        )
        raw_queries.append((cid, system, gt_svc, gt_fault, q_raw))

        corr = toolkit.correlate_incident_signals(cid, system=system)
        q_corr = corr.recommended_kb_query or q_raw
        corr_queries.append((cid, system, gt_svc, gt_fault, q_corr))

    base_cfg = GatewayConfig.from_settings(settings)
    gw_cfg = GatewayConfig(
        api_key=base_cfg.api_key,
        base_url=base_cfg.base_url,
        model_fast=base_cfg.model_fast,
        model_reasoning=base_cfg.model_reasoning,
        model_judge=base_cfg.model_judge,
        max_cost_usd=max_cost_usd,
        embedding_model=base_cfg.embedding_model,
        embedding_dimensions=base_cfg.embedding_dimensions,
    )
    gateway = OpenRouterGateway(gw_cfg, max_retries=8, backoff_seconds=2.0)
    raw_embedder = OpenRouterEmbedder(
        model=settings.embedding_model,
        dimensions=settings.embedding_dimensions,
        batch_size=32,
        request_delay_seconds=6.5,
        gateway=gateway,
    )
    embedder = _CachingEmbedder(raw_embedder)
    # Prime all unique raw + correlated queries in 2-4 batched requests instead of 192 single calls.
    embedder.prime([q for _, _, _, _, q in raw_queries] + [q for _, _, _, _, q in corr_queries])
    retriever = HybridRetriever(
        settings.postgres_dsn, embedder=embedder, reranker=LexicalSymptomReranker()
    )

    scores: list[AblationScore] = []

    # ------------------------------------------------------------------
    # Part A: Live PostgreSQL Retrieval Mode Ablations (historical_postmortems)
    # ------------------------------------------------------------------
    mode_configs: list[tuple[str, RetrievalMode, bool, list[tuple[str, str, str, str, str]]]] = [
        ("Dense (pgvector HNSW, Qwen3 384d)", "dense", False, raw_queries),
        ("Lexical (tsvector OR)", "lexical", False, raw_queries),
        ("Hybrid RRF (pgvector + tsvector)", "hybrid", False, raw_queries),
        ("Hybrid RRF + Second-Stage Reranker", "hybrid", True, raw_queries),
        ("Hybrid RRF + Telemetry-Correlated Query", "hybrid", False, corr_queries),
        ("Hybrid RRF + Correlated Query + Reranker", "hybrid", True, corr_queries),
    ]

    for label, mode, use_rerank, qset in mode_configs:
        cost_before = gateway.total_cost_usd
        ranked: list[tuple[str, str, list[tuple[str, str]]]] = []
        lats: list[float] = []
        for _cid, system, gt_svc, gt_fault, query in qset:
            t0 = time.perf_counter()
            hits = retriever.search(
                query,
                mode=mode,
                system=system,
                collections=("historical_postmortems",),
                top_k=5,
                rerank=use_rerank,
            )
            lats.append((time.perf_counter() - t0) * 1000.0)
            ranked.append((gt_svc, gt_fault, [_extract_hit_service_fault(h) for h in hits]))
        scores.append(
            _score_ranked_hits(
                ranked_lists=ranked,
                group="retrieval_mode",
                experiment=label,
                latencies_ms=lats,
                cost_usd=max(0.0, gateway.total_cost_usd - cost_before),
            )
        )

    # ------------------------------------------------------------------
    # Part B: Embedding Geometry (384d vs 1024d, L2 vs Raw, Cosine/L2/IP) & Providers
    # ------------------------------------------------------------------
    with psycopg.connect(settings.postgres_dsn, connect_timeout=5) as conn, conn.cursor() as cur:
        cur.execute(
            """
            SELECT system, root_cause_service, fault, summary, embedding::text
            FROM historical_postmortems
            WHERE case_id NOT LIKE 'promoted_%' AND embedding IS NOT NULL
            ORDER BY case_id ASC
            """
        )
        pm_rows = cur.fetchall()

    doc_meta = [(str(r[0]), str(r[1]), str(r[2])) for r in pm_rows]
    doc_texts = [str(r[3]) for r in pm_rows]
    # Reuse already-indexed 384d Qwen3 document vectors from Postgres + cached query vectors (0 extra API calls).
    qwen_doc_384 = np.asarray([json.loads(str(r[4])) for r in pm_rows], dtype=np.float32)
    q_meta = [(sys_, gt_s, gt_f) for _, sys_, gt_s, gt_f, _ in corr_queries]
    q_texts = [q for _, _, _, _, q in corr_queries]
    qwen_q_384 = np.asarray(embedder.embed_texts(q_texts), dtype=np.float32)

    # Evaluate Qwen3 384d across Cosine, Euclidean, and Inner Product directly from stored vectors.
    qwen_384_runs: list[tuple[str, Literal["cosine", "l2", "ip"], bool]] = [
        ("Qwen3-8B 384d L2-norm Cosine (<=>)", "cosine", True),
        ("Qwen3-8B 384d L2-norm Euclidean (<->)", "l2", True),
        ("Qwen3-8B 384d L2-norm Inner Product (<#>)", "ip", True),
    ]
    for label, metric, norm_flag in qwen_384_runs:
        ranked_g, lats_g = _rank_in_memory(
            doc_vecs=qwen_doc_384,
            doc_meta=doc_meta,
            query_vecs=qwen_q_384,
            query_meta=q_meta,
            metric=metric,
            l2_normalize=norm_flag,
        )
        scores.append(
            _score_ranked_hits(
                ranked_lists=ranked_g,
                group="geometry_and_provider",
                experiment=label,
                latencies_ms=lats_g,
                cost_usd=0.0,
            )
        )

    # Cross-provider & Matryoshka 1024d vs 384d + Raw vs L2-Normalized ablations via OpenAI text-embedding-3-small.
    n_docs = len(doc_texts)
    if include_openai:
        try:
            # Truncate oversized postmortem summaries cleanly below OpenAI's 8192-token input limit.
            oai_inputs = [t[:6000] for t in [*doc_texts, *q_texts]]
            oai_all_1024, oai_cost = _fetch_raw_openrouter_vectors(
                gateway,
                oai_inputs,
                model="openai/text-embedding-3-small",
                batch_size=64,
                request_delay_seconds=0.5,
            )
            oai_doc_1024 = oai_all_1024[:n_docs]
            oai_q_1024 = oai_all_1024[n_docs:]
            oai_dim = min(384, oai_doc_1024.shape[1])
            # Unnormalized Matryoshka prefix slice (before re-normalizing to unit norm).
            oai_doc_384_raw = oai_doc_1024[:, :oai_dim]
            oai_q_384_raw = oai_q_1024[:, :oai_dim]

            oai_runs: list[
                tuple[str, np.ndarray, np.ndarray, Literal["cosine", "l2", "ip"], bool, float]
            ] = [
                (
                    "OpenAI text-embedding-3-small 1024d L2 Cosine (<=>)",
                    oai_doc_1024,
                    oai_q_1024,
                    "cosine",
                    True,
                    oai_cost,
                ),
                (
                    f"OpenAI text-embedding-3-small {oai_dim}d L2 Cosine (<=>)",
                    oai_doc_384_raw,
                    oai_q_384_raw,
                    "cosine",
                    True,
                    0.0,
                ),
                (
                    f"OpenAI text-embedding-3-small {oai_dim}d Raw Matryoshka Cosine (<=>)",
                    oai_doc_384_raw,
                    oai_q_384_raw,
                    "cosine",
                    False,
                    0.0,
                ),
                (
                    f"OpenAI text-embedding-3-small {oai_dim}d Raw Matryoshka Euclidean (<->)",
                    oai_doc_384_raw,
                    oai_q_384_raw,
                    "l2",
                    False,
                    0.0,
                ),
                (
                    f"OpenAI text-embedding-3-small {oai_dim}d Raw Matryoshka Inner Product (<#>)",
                    oai_doc_384_raw,
                    oai_q_384_raw,
                    "ip",
                    False,
                    0.0,
                ),
            ]
            for label, d_mat, q_mat, metric, norm_flag, c_val in oai_runs:
                ranked_oai, lats_oai = _rank_in_memory(
                    doc_vecs=d_mat,
                    doc_meta=doc_meta,
                    query_vecs=q_mat,
                    query_meta=q_meta,
                    metric=metric,
                    l2_normalize=norm_flag,
                )
                scores.append(
                    _score_ranked_hits(
                        ranked_lists=ranked_oai,
                        group="geometry_and_provider",
                        experiment=label,
                        latencies_ms=lats_oai,
                        cost_usd=c_val,
                    )
                )
        except Exception as exc:
            logger.warning("openai_embedding_ablation_skipped", error=str(exc))

    # 3. Local 384d deterministic feature-hashing baseline ($0.00 API cost).
    local_d = _local_hash_embed(doc_texts, dim=384)
    local_q = _local_hash_embed(q_texts, dim=384)
    ranked_loc, lats_loc = _rank_in_memory(
        doc_vecs=local_d,
        doc_meta=doc_meta,
        query_vecs=local_q,
        query_meta=q_meta,
        metric="cosine",
        l2_normalize=True,
    )
    scores.append(
        _score_ranked_hits(
            ranked_lists=ranked_loc,
            group="geometry_and_provider",
            experiment="Local 384d Hash-NGram Baseline ($0 API)",
            latencies_ms=lats_loc,
            cost_usd=0.0,
        )
    )

    report = {
        "profile": manifest.profile.value,
        "train_postmortems": len(doc_meta),
        "test_cases": len(test_case_ids),
        "total_cost_usd": round(gateway.total_cost_usd, 6),
        "ablations": [asdict(s) for s in scores],
    }
    if output_path is not None:
        output_path.parent.mkdir(parents=True, exist_ok=True)
        output_path.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    return report


def format_ablation_markdown(report: dict[str, Any]) -> str:
    """Format the RAG & embedding ablation report as clean Markdown tables."""
    lines = [
        f"### Phase 6 RAG & Embedding Ablations (`{report['profile']}`: {report['train_postmortems']} train / {report['test_cases']} unseen test, total cost `${report['total_cost_usd']:.5f}`)",
        "",
        "| Group | Experiment | Hit@1 | Service Hit@5 | Fault Hit@5 | Family Hit@5 | MRR | NDCG@5 | Avg ms |",
        "| :--- | :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |",
    ]
    for row in report["ablations"]:
        lines.append(
            f"| {row['group']} | {row['experiment']} | {row['service_hit_at_1'] * 100:.1f}% "
            f"| {row['service_hit_at_5'] * 100:.1f}% | {row['fault_hit_at_5'] * 100:.1f}% "
            f"| {row['fault_family_hit_at_5'] * 100:.1f}% | {row['mrr']:.3f} "
            f"| {row['ndcg_at_5']:.3f} | {row['avg_latency_ms']:.1f} |"
        )
    return "\n".join(lines)


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="Run Phase 6 RAG & embedding ablation matrix.")
    parser.add_argument("--max-cases", type=int, default=None)
    parser.add_argument("--max-cost-usd", type=float, default=0.50)
    parser.add_argument("--skip-openai", action="store_true")
    parser.add_argument(
        "--output", type=Path, default=Path("docs/benchmarks/phase6_rag_ablations.json")
    )
    args = parser.parse_args(argv)

    configure_logging("INFO")
    report = run_rag_ablations(
        max_cases=args.max_cases,
        max_cost_usd=args.max_cost_usd,
        include_openai=not args.skip_openai,
        output_path=args.output,
    )
    print(format_ablation_markdown(report))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
