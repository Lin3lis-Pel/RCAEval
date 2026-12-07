"""Unified PostgreSQL hybrid RAG storage and retrieval (pgvector HNSW + tsvector RRF)."""

from __future__ import annotations

import json
from collections.abc import Sequence
from dataclasses import dataclass, field
from typing import Any, Literal, Protocol

import psycopg
from psycopg.types.json import Jsonb

from packages.rag.embedder import Embedder
from packages.rag.log_miner import LogTemplateRecord
from services.pipeline.kb_builder import KBDocumentRecord, PostmortemRecord

RetrievalMode = Literal["dense", "lexical", "hybrid"]
CollectionName = Literal["kb_documents", "historical_postmortems", "log_templates"]

ALL_COLLECTIONS: tuple[CollectionName, ...] = (
    "kb_documents",
    "historical_postmortems",
    "log_templates",
)


@dataclass(frozen=True)
class SearchHit:
    """Normalized retrieval hit returned across dense, lexical, and hybrid search modes."""

    collection: CollectionName
    item_id: str
    title: str
    content: str
    score: float
    metadata: dict[str, Any] = field(default_factory=dict)


class Reranker(Protocol):
    """Optional second-stage reranker seam (e.g., cross-encoder or LLM reranker)."""

    def rerank(self, query: str, hits: list[SearchHit], top_k: int) -> list[SearchHit]: ...


def _vector_literal(values: Sequence[float]) -> str:
    return "[" + ",".join(f"{float(v):.8f}" for v in values) + "]"


def reciprocal_rank_fusion(
    ranked_lists: Sequence[Sequence[SearchHit]],
    *,
    k: int = 60,
    top_k: int = 5,
) -> list[SearchHit]:
    """Fuse ranked candidate lists via Reciprocal Rank Fusion (`sum(1 / (k + rank))`).

    RRF is scale-invariant, so cosine similarities (0..1) and PostgreSQL `ts_rank_cd`
    lexical scores combine cleanly without fragile manual weight tuning.
    """
    scores: dict[tuple[str, str], float] = {}
    exemplars: dict[tuple[str, str], SearchHit] = {}

    for results in ranked_lists:
        for rank, hit in enumerate(results, start=1):
            key = (hit.collection, hit.item_id)
            scores[key] = scores.get(key, 0.0) + (1.0 / (k + rank))
            if key not in exemplars:
                exemplars[key] = hit

    ordered_keys = sorted(scores, key=lambda key: (-scores[key], key))[:top_k]
    return [
        SearchHit(
            collection=exemplars[key].collection,
            item_id=exemplars[key].item_id,
            title=exemplars[key].title,
            content=exemplars[key].content,
            score=scores[key],
            metadata=exemplars[key].metadata,
        )
        for key in ordered_keys
    ]


_UPSERT_KB_SQL = """
INSERT INTO kb_documents (
    doc_id, source_path, doc_type, system, fault_category, title, content, metadata, embedding, updated_at
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s, %s::vector, NOW())
ON CONFLICT (doc_id) DO UPDATE SET
    source_path = EXCLUDED.source_path,
    doc_type = EXCLUDED.doc_type,
    system = EXCLUDED.system,
    fault_category = EXCLUDED.fault_category,
    title = EXCLUDED.title,
    content = EXCLUDED.content,
    metadata = EXCLUDED.metadata,
    embedding = EXCLUDED.embedding,
    updated_at = NOW();
"""

_UPSERT_POSTMORTEM_SQL = """
INSERT INTO historical_postmortems (
    case_id, system, root_cause_service, fault, fault_description, summary, symptom_fingerprint, embedding
)
VALUES (%s, %s, %s, %s, %s, %s, %s, %s::vector)
ON CONFLICT (case_id) DO UPDATE SET
    system = EXCLUDED.system,
    root_cause_service = EXCLUDED.root_cause_service,
    fault = EXCLUDED.fault,
    fault_description = EXCLUDED.fault_description,
    summary = EXCLUDED.summary,
    symptom_fingerprint = EXCLUDED.symptom_fingerprint,
    embedding = EXCLUDED.embedding;
"""

_UPSERT_TEMPLATE_SQL = """
INSERT INTO log_templates (
    system, service, template_id, template_text, sample_count, error_rate, embedding, updated_at
)
VALUES (%s, %s, %s, %s, %s, %s, %s::vector, NOW())
ON CONFLICT (system, service, template_id) DO UPDATE SET
    template_text = EXCLUDED.template_text,
    sample_count = EXCLUDED.sample_count,
    error_rate = EXCLUDED.error_rate,
    embedding = EXCLUDED.embedding,
    updated_at = NOW();
"""


def upsert_kb_documents(
    dsn: str,
    documents: Sequence[KBDocumentRecord],
    embeddings: Sequence[Sequence[float]],
) -> int:
    """Upsert curated SRE runbooks and topology documents with dense vectors."""
    if len(documents) != len(embeddings):
        raise ValueError("documents and embeddings length mismatch")
    if not documents:
        return 0

    rows = [
        (
            doc.doc_id,
            doc.source_path,
            doc.doc_type,
            doc.system,
            doc.fault_category,
            doc.title,
            doc.content,
            Jsonb(doc.metadata),
            _vector_literal(vec),
        )
        for doc, vec in zip(documents, embeddings, strict=True)
    ]
    with psycopg.connect(dsn, connect_timeout=5) as conn, conn.transaction(), conn.cursor() as cur:
        cur.executemany(_UPSERT_KB_SQL, rows)
    return len(rows)


def upsert_historical_postmortems(
    dsn: str,
    postmortems: Sequence[PostmortemRecord],
    embeddings: Sequence[Sequence[float]],
) -> int:
    """Upsert 80%-split historical incident postmortems with dense vectors."""
    if len(postmortems) != len(embeddings):
        raise ValueError("postmortems and embeddings length mismatch")
    if not postmortems:
        return 0

    rows = [
        (
            pm.case_id,
            pm.system,
            pm.root_cause_service,
            pm.fault,
            pm.fault_description,
            pm.summary,
            Jsonb(pm.symptom_fingerprint),
            _vector_literal(vec),
        )
        for pm, vec in zip(postmortems, embeddings, strict=True)
    ]
    with psycopg.connect(dsn, connect_timeout=5) as conn, conn.transaction(), conn.cursor() as cur:
        cur.executemany(_UPSERT_POSTMORTEM_SQL, rows)
    return len(rows)


def upsert_log_templates(
    dsn: str,
    templates: Sequence[LogTemplateRecord],
    embeddings: Sequence[Sequence[float]],
) -> int:
    """Upsert Drain3 log templates keyed by `(system, service, template_id)`."""
    if len(templates) != len(embeddings):
        raise ValueError("templates and embeddings length mismatch")
    if not templates:
        return 0

    rows = [
        (
            tpl.system,
            tpl.service,
            tpl.template_id,
            tpl.template_text,
            tpl.sample_count,
            tpl.error_rate,
            _vector_literal(vec),
        )
        for tpl, vec in zip(templates, embeddings, strict=True)
    ]
    with psycopg.connect(dsn, connect_timeout=5) as conn, conn.transaction(), conn.cursor() as cur:
        cur.executemany(_UPSERT_TEMPLATE_SQL, rows)
    return len(rows)


class HybridRetriever:
    """PostgreSQL hybrid retriever supporting dense, lexical, RRF hybrid, and reranked search."""

    def __init__(
        self,
        dsn: str,
        embedder: Embedder,
        *,
        reranker: Reranker | None = None,
    ) -> None:
        self._dsn = dsn
        self._embedder = embedder
        self._reranker = reranker

    def search(
        self,
        query: str,
        *,
        mode: RetrievalMode = "hybrid",
        system: str | None = None,
        collections: Sequence[CollectionName] = ALL_COLLECTIONS,
        top_k: int = 5,
        rerank: bool = False,
    ) -> list[SearchHit]:
        """Search selected PostgreSQL RAG tables using dense, lexical, or RRF hybrid mode."""
        if not query.strip() or top_k <= 0:
            return []

        candidate_limit = max(top_k * 3, 15)
        query_vec_literal: str | None = None
        if mode in ("dense", "hybrid"):
            query_vec = self._embedder.embed_texts([query])[0]
            query_vec_literal = _vector_literal(query_vec)

        dense_hits: list[SearchHit] = []
        lexical_hits: list[SearchHit] = []

        with psycopg.connect(self._dsn, connect_timeout=5) as conn, conn.cursor() as cur:
            for collection in collections:
                if query_vec_literal is not None:
                    dense_hits.extend(
                        self._query_dense(
                            cur,
                            collection=collection,
                            vector_literal=query_vec_literal,
                            system=system,
                            limit=candidate_limit,
                        )
                    )
                if mode in ("lexical", "hybrid"):
                    lexical_hits.extend(
                        self._query_lexical(
                            cur,
                            collection=collection,
                            query=query,
                            system=system,
                            limit=candidate_limit,
                        )
                    )

        dense_hits.sort(key=lambda h: h.score, reverse=True)
        lexical_hits.sort(key=lambda h: h.score, reverse=True)

        if mode == "dense":
            results = dense_hits[:top_k]
        elif mode == "lexical":
            results = lexical_hits[:top_k]
        else:
            results = reciprocal_rank_fusion([dense_hits, lexical_hits], top_k=top_k)

        if rerank and self._reranker is not None and results:
            return self._reranker.rerank(query, results, top_k=top_k)
        return results

    def _query_dense(
        self,
        cur: psycopg.Cursor[Any],
        *,
        collection: CollectionName,
        vector_literal: str,
        system: str | None,
        limit: int,
    ) -> list[SearchHit]:
        if collection == "kb_documents":
            cur.execute(
                """
                SELECT doc_id, title, content, 1 - (embedding <=> %s::vector) AS score,
                       doc_type, system, fault_category, source_path
                FROM kb_documents
                WHERE embedding IS NOT NULL
                  AND (%s::text IS NULL OR system IS NULL OR system = 'all' OR system = %s)
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vector_literal, system, system, vector_literal, limit),
            )
            return [
                SearchHit(
                    collection="kb_documents",
                    item_id=str(row[0]),
                    title=str(row[1]),
                    content=str(row[2]),
                    score=float(row[3]),
                    metadata={
                        "doc_type": row[4],
                        "system": row[5],
                        "fault_category": row[6],
                        "source_path": row[7],
                    },
                )
                for row in cur.fetchall()
            ]

        if collection == "historical_postmortems":
            cur.execute(
                """
                SELECT case_id, root_cause_service || ' (' || fault || ')' AS title,
                       summary, 1 - (embedding <=> %s::vector) AS score,
                       system, root_cause_service, fault, symptom_fingerprint
                FROM historical_postmortems
                WHERE embedding IS NOT NULL
                  AND (%s::text IS NULL OR system = %s)
                ORDER BY embedding <=> %s::vector
                LIMIT %s
                """,
                (vector_literal, system, system, vector_literal, limit),
            )
            return [
                SearchHit(
                    collection="historical_postmortems",
                    item_id=str(row[0]),
                    title=str(row[1]),
                    content=str(row[2]),
                    score=float(row[3]),
                    metadata={
                        "system": row[4],
                        "root_cause_service": row[5],
                        "fault": row[6],
                        "symptom_fingerprint": (
                            row[7] if isinstance(row[7], dict) else json.loads(str(row[7]))
                        ),
                    },
                )
                for row in cur.fetchall()
            ]

        cur.execute(
            """
            SELECT template_id, service || ':' || template_id AS title,
                   template_text, 1 - (embedding <=> %s::vector) AS score,
                   system, service, sample_count, error_rate
            FROM log_templates
            WHERE embedding IS NOT NULL
              AND (%s::text IS NULL OR system = %s)
            ORDER BY embedding <=> %s::vector
            LIMIT %s
            """,
            (vector_literal, system, system, vector_literal, limit),
        )
        return [
            SearchHit(
                collection="log_templates",
                item_id=f"{row[4]}:{row[5]}:{row[0]}",
                title=str(row[1]),
                content=str(row[2]),
                score=float(row[3]),
                metadata={
                    "system": row[4],
                    "service": row[5],
                    "template_id": row[0],
                    "sample_count": int(row[6]),
                    "error_rate": float(row[7]),
                },
            )
            for row in cur.fetchall()
        ]

    def _query_lexical(
        self,
        cur: psycopg.Cursor[Any],
        *,
        collection: CollectionName,
        query: str,
        system: str | None,
        limit: int,
    ) -> list[SearchHit]:
        if collection == "kb_documents":
            cur.execute(
                """
                SELECT doc_id, title, content,
                       ts_rank_cd(content_tsv, websearch_to_tsquery('english', %s)) AS score,
                       doc_type, system, fault_category, source_path
                FROM kb_documents
                WHERE content_tsv @@ websearch_to_tsquery('english', %s)
                  AND (%s::text IS NULL OR system IS NULL OR system = 'all' OR system = %s)
                ORDER BY score DESC
                LIMIT %s
                """,
                (query, query, system, system, limit),
            )
            return [
                SearchHit(
                    collection="kb_documents",
                    item_id=str(row[0]),
                    title=str(row[1]),
                    content=str(row[2]),
                    score=float(row[3]),
                    metadata={
                        "doc_type": row[4],
                        "system": row[5],
                        "fault_category": row[6],
                        "source_path": row[7],
                    },
                )
                for row in cur.fetchall()
            ]

        if collection == "historical_postmortems":
            cur.execute(
                """
                SELECT case_id, root_cause_service || ' (' || fault || ')' AS title,
                       summary,
                       ts_rank_cd(summary_tsv, websearch_to_tsquery('english', %s)) AS score,
                       system, root_cause_service, fault, symptom_fingerprint
                FROM historical_postmortems
                WHERE summary_tsv @@ websearch_to_tsquery('english', %s)
                  AND (%s::text IS NULL OR system = %s)
                ORDER BY score DESC
                LIMIT %s
                """,
                (query, query, system, system, limit),
            )
            return [
                SearchHit(
                    collection="historical_postmortems",
                    item_id=str(row[0]),
                    title=str(row[1]),
                    content=str(row[2]),
                    score=float(row[3]),
                    metadata={
                        "system": row[4],
                        "root_cause_service": row[5],
                        "fault": row[6],
                        "symptom_fingerprint": (
                            row[7] if isinstance(row[7], dict) else json.loads(str(row[7]))
                        ),
                    },
                )
                for row in cur.fetchall()
            ]

        cur.execute(
            """
            SELECT template_id, service || ':' || template_id AS title,
                   template_text,
                   ts_rank_cd(template_tsv, websearch_to_tsquery('english', %s)) AS score,
                   system, service, sample_count, error_rate
            FROM log_templates
            WHERE template_tsv @@ websearch_to_tsquery('english', %s)
              AND (%s::text IS NULL OR system = %s)
            ORDER BY score DESC
            LIMIT %s
            """,
            (query, query, system, system, limit),
        )
        return [
            SearchHit(
                collection="log_templates",
                item_id=f"{row[4]}:{row[5]}:{row[0]}",
                title=str(row[1]),
                content=str(row[2]),
                score=float(row[3]),
                metadata={
                    "system": row[4],
                    "service": row[5],
                    "template_id": row[0],
                    "sample_count": int(row[6]),
                    "error_rate": float(row[7]),
                },
            )
            for row in cur.fetchall()
        ]
