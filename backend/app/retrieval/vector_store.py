"""Vector store: pgvector similarity search over session-scoped chunks.

This module is the only place that talks to pgvector; it owns the SQLAlchemy
query that ranks ``document_chunks`` by cosine distance against a query
embedding. Embedding the query and interpreting the results lives in
``retriever.py``.

Cosine distance (``<=>``) is used because Phase 2 stores L2-normalized
embeddings, so distance is monotonically equivalent to ``1 - cosine``
similarity. Higher similarity means a more relevant chunk.
"""

from __future__ import annotations

import re
import uuid

from sqlalchemy import func, select
from sqlalchemy.orm import Session as DbSession

from app.db.enums import DocumentStatus
from app.db.models.document import Document
from app.db.models.document_chunk import DocumentChunk


class RetrievedChunk:
    """One chunk returned by similarity search with its ranking metadata.

    ``score`` is cosine similarity to the query (1 - cosine distance), so a
    higher score means the chunk is more relevant.
    """

    __slots__ = (
        "chunk_id",
        "document_id",
        "chunk_index",
        "page_number",
        "content",
        "score",
        "metadata",
    )

    def __init__(
        self,
        *,
        chunk_id: uuid.UUID,
        document_id: uuid.UUID,
        chunk_index: int,
        page_number: int | None,
        content: str,
        score: float,
        metadata: dict | None = None,
    ) -> None:
        self.chunk_id = chunk_id
        self.document_id = document_id
        self.chunk_index = chunk_index
        self.page_number = page_number
        self.content = content
        self.score = score
        self.metadata = metadata

    @property
    def section(self) -> str | None:
        """Canonical section label from chunk metadata, if present."""
        if not self.metadata:
            return None
        value = self.metadata.get("section")
        return value if isinstance(value, str) and value.strip() else None

    @property
    def section_heading(self) -> str | None:
        """Original document heading text from chunk metadata, if present."""
        if not self.metadata:
            return None
        value = self.metadata.get("section_heading")
        return value if isinstance(value, str) and value.strip() else None

    def __eq__(self, other: object) -> bool:
        if not isinstance(other, RetrievedChunk):
            return NotImplemented
        return (
            self.chunk_id == other.chunk_id
            and self.document_id == other.document_id
            and self.chunk_index == other.chunk_index
            and self.page_number == other.page_number
            and self.content == other.content
            and self.score == other.score
            and self.metadata == other.metadata
        )

    def __repr__(self) -> str:  # pragma: no cover - debugging aid
        return (
            f"RetrievedChunk(chunk_id={self.chunk_id}, document_id={self.document_id}, "
            f"chunk_index={self.chunk_index}, page_number={self.page_number}, "
            f"score={self.score:.4f})"
        )


def similarity_search(
    db: DbSession,
    query_embedding: list[float],
    *,
    session_id: uuid.UUID,
    top_k: int,
) -> list[RetrievedChunk]:
    """Return the ``top_k`` chunks most similar to ``query_embedding``.

    Results are scoped to chunks belonging to documents in ``session_id`` and
    ordered by ascending cosine distance (most similar first). Only chunks with
    a stored embedding are considered. Returns an empty list when the session
    has no searchable chunks.
    """
    # Pass the raw query vector (a list) so the `<=>` operator binds it with the
    # column's Vector type and returns a real cosine distance (float). Wrapping
    # it in `Vector(...)` passes a Vector type instance as the operand instead,
    # which breaks the returned value (float() fails on it).
    distance_col = DocumentChunk.embedding.cosine_distance(query_embedding)

    rows = db.execute(
        select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            DocumentChunk.chunk_index,
            DocumentChunk.page_number,
            DocumentChunk.content,
            DocumentChunk.meta.label("metadata"),
            distance_col.label("distance"),
        )
        .join(Document, Document.id == DocumentChunk.document_id)
        .where(
            Document.session_id == session_id,
            DocumentChunk.embedding.is_not(None),
        )
        .order_by(distance_col)
        .limit(top_k)
    ).all()

    return [
        RetrievedChunk(
            chunk_id=row.id,
            document_id=row.document_id,
            chunk_index=row.chunk_index,
            page_number=row.page_number,
            content=row.content,
            score=1.0 - float(row.distance),
            metadata=row.metadata,
        )
        for row in rows
    ]


def fetch_by_sections(
    db: DbSession,
    *,
    session_id: uuid.UUID,
    sections: tuple[str, ...] | list[str],
    query_embedding: list[float] | None = None,
    limit: int | None = None,
) -> list[RetrievedChunk]:
    """Fetch processed chunks in ``session_id`` whose JSONB ``section`` matches.

    Strictly scoped to ``session_id`` and ``DocumentStatus.PROCESSED``. When
    ``query_embedding`` is provided, each returned chunk carries its exact
    cosine similarity score; otherwise ``score`` defaults to ``0.0``.
    Ordered deterministically by ``(page_number, chunk_index)``.
    """
    if not sections:
        return []

    section_col = DocumentChunk.meta["section"].astext
    filters = (
        Document.session_id == session_id,
        Document.status == DocumentStatus.PROCESSED,
        DocumentChunk.embedding.is_not(None),
        section_col.in_(tuple(sections)),
    )

    if query_embedding is not None:
        distance_col = DocumentChunk.embedding.cosine_distance(query_embedding)
        stmt = select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            DocumentChunk.chunk_index,
            DocumentChunk.page_number,
            DocumentChunk.content,
            DocumentChunk.meta.label("metadata"),
            distance_col.label("distance"),
        )
    else:
        stmt = select(
            DocumentChunk.id,
            DocumentChunk.document_id,
            DocumentChunk.chunk_index,
            DocumentChunk.page_number,
            DocumentChunk.content,
            DocumentChunk.meta.label("metadata"),
        )

    stmt = (
        stmt.join(Document, Document.id == DocumentChunk.document_id)
        .where(*filters)
        .order_by(DocumentChunk.page_number.asc().nulls_last(), DocumentChunk.chunk_index.asc())
    )
    if limit is not None:
        stmt = stmt.limit(limit)

    rows = db.execute(stmt).all()
    return [
        RetrievedChunk(
            chunk_id=row.id,
            document_id=row.document_id,
            chunk_index=row.chunk_index,
            page_number=row.page_number,
            content=row.content,
            score=(1.0 - float(row.distance)) if query_embedding is not None else 0.0,
            metadata=row.metadata,
        )
        for row in rows
    ]


def _term_regex(term: str) -> str:
    """Build a PostgreSQL word-boundary case-insensitive regex for ``term``."""
    parts = [re.escape(part) for part in term.strip().split() if part]
    if not parts:
        return ""
    return r"\m" + r"\s+".join(parts) + r"\M"


def fetch_by_terms(
    db: DbSession,
    *,
    session_id: uuid.UUID,
    terms: tuple[str, ...] | list[str],
    query_embedding: list[float],
    limit_per_term: int = 2,
) -> dict[str, list[RetrievedChunk]]:
    """Fetch top-scoring processed chunks matching each explicit reference term.

    Strictly scoped to ``session_id`` and ``DocumentStatus.PROCESSED``. Uses
    PostgreSQL word-boundary regex matching (``~*``) so ``"Article 3"`` never
    matches ``"Article 32"``. Each term's matches are ordered by cosine
    similarity descending and bounded by ``limit_per_term``.
    """
    results: dict[str, list[RetrievedChunk]] = {}
    if not terms or limit_per_term <= 0:
        return results

    distance_col = DocumentChunk.embedding.cosine_distance(query_embedding)
    for term in terms:
        pattern = _term_regex(term)
        if not pattern:
            continue
        rows = db.execute(
            select(
                DocumentChunk.id,
                DocumentChunk.document_id,
                DocumentChunk.chunk_index,
                DocumentChunk.page_number,
                DocumentChunk.content,
                DocumentChunk.meta.label("metadata"),
                distance_col.label("distance"),
            )
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                Document.session_id == session_id,
                Document.status == DocumentStatus.PROCESSED,
                DocumentChunk.embedding.is_not(None),
                DocumentChunk.content.op("~*")(pattern),
            )
            .order_by(distance_col)
            .limit(limit_per_term)
        ).all()
        results[term] = [
            RetrievedChunk(
                chunk_id=row.id,
                document_id=row.document_id,
                chunk_index=row.chunk_index,
                page_number=row.page_number,
                content=row.content,
                score=1.0 - float(row.distance),
                metadata=row.metadata,
            )
            for row in rows
        ]
    return results


def count_by_sections(
    db: DbSession,
    *,
    session_id: uuid.UUID,
    sections: tuple[str, ...] | list[str],
) -> int:
    """Count processed chunks in ``session_id`` matching any of ``sections``."""
    if not sections:
        return 0
    section_col = DocumentChunk.meta["section"].astext
    return (
        db.scalar(
            select(func.count())
            .select_from(DocumentChunk)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(
                Document.session_id == session_id,
                Document.status == DocumentStatus.PROCESSED,
                DocumentChunk.embedding.is_not(None),
                section_col.in_(tuple(sections)),
            )
        )
        or 0
    )
