"""LLM-based retrieval relevance grading (Phase 4, step 2).

Grades all retrieved chunks for a query attempt in ONE structured JSON LLM
call (preserving semantic relevance distinct from cosine similarity). Strict
validation rejects malformed JSON, missing chunk judgements, duplicate
``chunk_id`` entries, and unknown identifiers without ever marking failed
parses as relevant.

Provider failures (including HTTP 429 and timeouts) surface immediately as
``LLMError`` so upstream callers do not spin in uncontrolled retries.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field

from app.core.config import settings
from app.core.exceptions import LLMError
from app.core.json_utils import extract_json_object as _extract_json_object
from app.core.logging import get_logger
from app.generation import llm
from app.retrieval.query_intent import QueryIntent
from app.retrieval.relevance_prompt import build_batch_relevance_prompt
from app.retrieval.vector_store import RetrievedChunk

logger = get_logger(__name__)

# Batch grading returns one object per chunk; keep headroom above the default
# 512 answer cap so the JSON array does not truncate on multi-chunk attempts.
_MIN_BATCH_MAX_TOKENS = 1024


@dataclass(frozen=True)
class ChunkRelevance:
    """Semantic relevance judgement for a single retrieved chunk."""

    chunk_id: uuid.UUID
    relevant: bool
    reason: str | None = None
    parse_failed: bool = False


@dataclass(frozen=True)
class LlmRetrievalGrading:
    """Aggregate LLM-based relevance grading over the retrieved chunks."""

    judgements: list[ChunkRelevance] = field(default_factory=list)
    relevant_count: int = 0
    failed_count: int = 0
    has_relevant_evidence: bool = False
    reason: str = ""


def _coerce_bool(value: object) -> bool | None:
    """Coerce a parsed JSON value to a strict bool, or None when ambiguous."""
    if isinstance(value, bool):
        return value
    if isinstance(value, str):
        normalized = value.strip().lower()
        if normalized in ("true", "yes", "1"):
            return True
        if normalized in ("false", "no", "0"):
            return False
    return None


def _clean_reason(value: object) -> str | None:
    if isinstance(value, str) and value.strip():
        return value.strip()
    return None


def _parse_judgement(chunk_id: uuid.UUID, raw: str) -> ChunkRelevance:
    """Parse a single-chunk LLM response into a ``ChunkRelevance``, never raising."""
    parsed = _extract_json_object(raw)
    if parsed is None:
        logger.warning("llm relevance output unparseable chunk_id=%s", chunk_id)
        return ChunkRelevance(chunk_id=chunk_id, relevant=False, parse_failed=True)

    relevant = _coerce_bool(parsed.get("relevant"))
    if relevant is None:
        logger.warning(
            "llm relevance output missing valid 'relevant' chunk_id=%s", chunk_id
        )
        return ChunkRelevance(chunk_id=chunk_id, relevant=False, parse_failed=True)

    return ChunkRelevance(
        chunk_id=chunk_id,
        relevant=relevant,
        reason=_clean_reason(parsed.get("reason")),
    )


def _parse_batch_judgements(
    chunks: list[RetrievedChunk], raw: str
) -> tuple[list[ChunkRelevance], str | None]:
    """Parse a batched JSON response into one ``ChunkRelevance`` per chunk.

    Never marks chunks relevant on parse failure, missing entries, duplicate
    chunk IDs, or unrecognized chunk IDs.
    """
    parsed = _extract_json_object(raw)
    if parsed is None:
        logger.warning("llm batch relevance output unparseable chunks=%s", len(chunks))
        return (
            [ChunkRelevance(chunk_id=c.chunk_id, relevant=False, parse_failed=True) for c in chunks],
            None,
        )

    # Allow legacy single-chunk JSON object when exactly one chunk was graded.
    if "judgements" not in parsed and len(chunks) == 1 and "relevant" in parsed:
        single = _parse_judgement(chunks[0].chunk_id, raw)
        return [single], None

    raw_items = parsed.get("judgements")
    if not isinstance(raw_items, list):
        logger.warning("llm batch relevance output missing 'judgements' list")
        return (
            [ChunkRelevance(chunk_id=c.chunk_id, relevant=False, parse_failed=True) for c in chunks],
            None,
        )

    expected_ids = {str(c.chunk_id): c.chunk_id for c in chunks}
    by_id: dict[uuid.UUID, ChunkRelevance] = {}

    for item in raw_items:
        if not isinstance(item, dict):
            continue
        raw_id = item.get("chunk_id")
        if not isinstance(raw_id, str) or raw_id.strip() not in expected_ids:
            logger.warning("llm batch relevance ignored unknown chunk_id")
            continue
        cid = expected_ids[raw_id.strip()]
        if cid in by_id:
            logger.warning("llm batch relevance ignored duplicate chunk_id=%s", cid)
            continue
        relevant = _coerce_bool(item.get("relevant"))
        if relevant is None:
            logger.warning("llm batch relevance invalid 'relevant' chunk_id=%s", cid)
            by_id[cid] = ChunkRelevance(chunk_id=cid, relevant=False, parse_failed=True)
            continue
        by_id[cid] = ChunkRelevance(
            chunk_id=cid,
            relevant=relevant,
            reason=_clean_reason(item.get("reason")),
        )

    judgements: list[ChunkRelevance] = []
    for chunk in chunks:
        entry = by_id.get(chunk.chunk_id)
        if entry is None:
            logger.warning(
                "llm batch relevance missing judgement chunk_id=%s", chunk.chunk_id
            )
            judgements.append(
                ChunkRelevance(chunk_id=chunk.chunk_id, relevant=False, parse_failed=True)
            )
        else:
            judgements.append(entry)

    return judgements, _clean_reason(parsed.get("summary"))


def grade_relevance(
    question: str,
    chunks: list[RetrievedChunk],
    *,
    client: llm.LLMClient | None = None,
    intent: QueryIntent | None = None,
) -> LlmRetrievalGrading:
    """Judge all ``chunks`` in a single batched LLM call.

    Empty ``chunks`` makes no LLM call. An explicitly supplied ``client``
    bypasses provider config. Provider failures (timeouts, HTTP 429, network
    errors) surface immediately as ``LLMError``.
    """
    if not chunks:
        return LlmRetrievalGrading(
            judgements=[],
            relevant_count=0,
            failed_count=0,
            has_relevant_evidence=False,
            reason="no chunks to grade",
        )

    llm_client = client if client is not None else llm.get_llm_client("relevance")
    prompt_text = build_batch_relevance_prompt(question, chunks, intent=intent)
    max_tokens = max(settings.llm_max_tokens, _MIN_BATCH_MAX_TOKENS)

    try:
        raw = llm_client.complete(prompt_text, max_tokens=max_tokens)
    except LLMError as exc:
        logger.warning(
            "llm relevance grading failed error=%s",
            type(exc.__cause__ or exc).__name__,
        )
        raise
    except Exception as exc:
        logger.error("llm relevance grading call failed error=%s", type(exc).__name__)
        raise LLMError("LLM relevance grading failed.") from exc

    judgements, summary = _parse_batch_judgements(chunks, raw)
    relevant_count = sum(1 for j in judgements if j.relevant)
    failed_count = sum(1 for j in judgements if j.parse_failed)

    base_reason = (
        f"{relevant_count} of {len(judgements)} chunks judged relevant"
        + (f", {failed_count} could not be parsed" if failed_count else "")
    )
    reason = f"{base_reason} ({summary})" if summary and failed_count == 0 else base_reason

    logger.info(
        "llm relevance graded (batched) chunks=%s relevant=%s failed=%s",
        len(judgements), relevant_count, failed_count,
    )

    return LlmRetrievalGrading(
        judgements=judgements,
        relevant_count=relevant_count,
        failed_count=failed_count,
        has_relevant_evidence=relevant_count > 0,
        reason=reason,
    )
