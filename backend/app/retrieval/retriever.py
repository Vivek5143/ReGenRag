"""Retrieval: embed the query and fetch top-k relevant chunks per session.

Reuses the same local embedding model used for ingestion (all-MiniLM-L6-v2) so
queries live in the same 384-dim space as stored document chunks. Ranked search
itself is delegated to ``vector_store.similarity_search`` (pgvector).
"""

from __future__ import annotations

import re
import uuid

from sqlalchemy.orm import Session as DbSession

from app.core.config import settings
from app.core.logging import get_logger
from app.ingestion import embedder
from app.retrieval import vector_store

logger = get_logger(__name__)


def embed_query(question: str) -> list[float]:
    """Embed a single query into the same normalized space as document chunks."""
    vectors = embedder.embed_texts([question])
    return vectors[0]


def retrieve(
    db: DbSession,
    session_id: uuid.UUID,
    question: str,
    top_k: int | None = None,
) -> list[vector_store.RetrievedChunk]:
    """Return the ``top_k`` most relevant chunks for ``question`` in a session.

    ``top_k`` defaults to the configured ``RAG_TOP_K``. The query is embedded
    with the shared local model, then ranked against the session's chunks via
    pgvector cosine similarity. Returns an empty list when the session has no
    searchable chunks.
    """
    k = top_k if top_k is not None else settings.rag_top_k
    query_embedding = embed_query(question)
    chunks = vector_store.similarity_search(
        db, query_embedding, session_id=session_id, top_k=k
    )
    logger.info(
        "retrieval completed session_id=%s k=%s hits=%s",
        session_id, k, len(chunks),
    )
    return chunks


def retrieve_with_sections(
    db: DbSession,
    session_id: uuid.UUID,
    question: str,
    *,
    top_k: int | None = None,
    sections: tuple[str, ...] | list[str] = (),
    max_combined: int | None = None,
) -> list[vector_store.RetrievedChunk]:
    """Augment dense ``top_k`` retrieval with section-targeted chunks.

    Embeds ``question`` once, preserves semantic hits and their cosine scores,
    then appends any missing chunks in ``session_id`` matching ``sections``.
    Deduplicates by ``chunk_id`` and caps total count at ``max_combined``
    (defaulting to ``settings.rag_max_combined_chunks``).
    """
    k = top_k if top_k is not None else settings.rag_top_k
    cap = max(k, max_combined if max_combined is not None else settings.rag_max_combined_chunks)
    query_embedding = embed_query(question)

    semantic_hits = vector_store.similarity_search(
        db, query_embedding, session_id=session_id, top_k=k
    )
    if not sections:
        logger.info(
            "retrieval completed session_id=%s k=%s hits=%s",
            session_id, k, len(semantic_hits),
        )
        return semantic_hits

    targeted_hits = vector_store.fetch_by_sections(
        db,
        session_id=session_id,
        sections=sections,
        query_embedding=query_embedding,
        limit=cap,
    )

    combined: list[vector_store.RetrievedChunk] = []
    seen_ids: set[uuid.UUID] = set()
    # Keep targeted section hits guaranteed within the cap when both lists
    # together exceed ``cap``: add semantic hits first, then ensure missing
    # targeted chunks replace lowest-ranked non-targeted semantic hits if needed.
    targeted_set = set(sections)
    for chunk in semantic_hits:
        if chunk.chunk_id in seen_ids:
            continue
        seen_ids.add(chunk.chunk_id)
        combined.append(chunk)

    missing_targeted = [c for c in targeted_hits if c.chunk_id not in seen_ids]
    for chunk in missing_targeted:
        if len(combined) < cap:
            seen_ids.add(chunk.chunk_id)
            combined.append(chunk)
        else:
            # Replace the lowest-scored non-targeted semantic hit so required
            # section evidence is never crowded out by weak unrelated chunks.
            replace_idx = next(
                (
                    i
                    for i in range(len(combined) - 1, -1, -1)
                    if (combined[i].section or "") not in targeted_set
                ),
                None,
            )
            if replace_idx is None:
                break
            seen_ids.discard(combined[replace_idx].chunk_id)
            combined[replace_idx] = chunk
            seen_ids.add(chunk.chunk_id)

    logger.info(
        "section-augmented retrieval session_id=%s k=%s semantic=%s targeted=%s combined=%s cap=%s",
        session_id, k, len(semantic_hits), len(targeted_hits), len(combined), cap,
    )
    return combined


def _chunk_contains_term(content: str, term: str) -> bool:
    parts = [re.escape(part) for part in term.strip().split() if part]
    if not parts:
        return True
    pattern = r"\b" + r"\s+".join(parts) + r"\b"
    return bool(re.search(pattern, content, re.I))


def retrieve_with_terms(
    db: DbSession,
    session_id: uuid.UUID,
    question: str,
    *,
    top_k: int | None = None,
    terms: tuple[str, ...] | list[str] = (),
    max_combined: int | None = None,
    limit_per_term: int = 2,
) -> list[vector_store.RetrievedChunk]:
    """Augment dense ``top_k`` retrieval for missing explicit reference terms.

    Preserves the original semantic hits, order, and cosine scores. Only terms
    absent from the dense ``top_k`` hits trigger a supplemental lookup (for
    example, when dense search returns ``Article 32`` chunks but misses
    ``Article 226``). Strictly bounded by ``max_combined``.
    """
    k = top_k if top_k is not None else settings.rag_top_k
    cap = max(k, max_combined if max_combined is not None else settings.rag_max_combined_chunks)
    query_embedding = embed_query(question)

    semantic_hits = vector_store.similarity_search(
        db, query_embedding, session_id=session_id, top_k=k
    )
    if not terms:
        logger.info(
            "retrieval completed session_id=%s k=%s hits=%s",
            session_id, k, len(semantic_hits),
        )
        return semantic_hits

    missing_terms = [
        term
        for term in terms
        if not any(_chunk_contains_term(chunk.content, term) for chunk in semantic_hits)
    ]
    if not missing_terms:
        logger.info(
            "retrieval completed session_id=%s k=%s hits=%s terms_covered=all",
            session_id, k, len(semantic_hits),
        )
        return semantic_hits

    term_hits = vector_store.fetch_by_terms(
        db,
        session_id=session_id,
        terms=missing_terms,
        query_embedding=query_embedding,
        limit_per_term=limit_per_term,
    )

    combined = list(semantic_hits)
    seen_ids = {chunk.chunk_id for chunk in combined}
    for term in missing_terms:
        for chunk in term_hits.get(term, ()):
            if chunk.chunk_id in seen_ids:
                continue
            if len(combined) >= cap:
                break
            seen_ids.add(chunk.chunk_id)
            combined.append(chunk)

    logger.info(
        "term-augmented retrieval session_id=%s k=%s semantic=%s missing_terms=%s combined=%s cap=%s",
        session_id, k, len(semantic_hits), len(missing_terms), len(combined), cap,
    )
    return combined
