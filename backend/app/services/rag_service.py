"""Baseline RAG orchestration.

Wires the Phase 3 pipeline end-to-end for a single query:

    question -> embed -> pgvector retrieval -> context -> LLM -> answer + sources

Keeps the pieces (retriever, context builder, generator) decoupled; this service
only validates the session and composes them. All failure modes surface as
domain exceptions that the API route maps to HTTP statuses.

Phase 4 (partial):
- Evidence gating decides whether generation is allowed.
- When evidence is insufficient, we rewrite the query for a later
  re-retrieval phase (Phase 4 Step 3).

Phase 5:
- Answer grounding evaluation via LLM judge.

Phase 6:
- Self-healing retry loop: bounded recovery from retrieval and grounding failures.
"""

from __future__ import annotations

import uuid
from dataclasses import dataclass, field
from enum import Enum

from sqlalchemy import func, select
from sqlalchemy.orm import Session as DbSession

from app.core.config import settings
from app.core.exceptions import NoProcessedDocumentError, RetrievalError
from app.core.logging import get_logger
from app.core.metrics import get_metrics, timer
from app.db.enums import DocumentStatus
from app.db.models.document import Document
from app.generation import generator
from app.evaluation import answer_quality, grounding
from app.ingestion.sections import MEANINGFUL_SECTION_VALUES
from app.retrieval import (
    context_builder,
    failure_classifier,
    llm_grader,
    query_intent,
    query_rewriter,
    retriever,
    similarity_grader,
)
from app.services import session_service

logger = get_logger(__name__)

# Safe character budget (~4k tokens) to keep multi-chunk context within
# provider prompt limits while preserving complete chunks.
_MAX_CONTEXT_CHARS = 16000


class RetrievalDecision(str, Enum):
    """Explicit final retrieval sufficiency decision."""

    SIMILARITY_PASSED = "SIMILARITY_PASSED"
    LLM_RESCUED = "LLM_RESCUED"
    INSUFFICIENT = "INSUFFICIENT"


class HealingAction(str, Enum):
    """Explicit names for self-healing recovery actions."""

    QUERY_REWRITE = "QUERY_REWRITE"
    RE_RETRIEVE = "RE_RETRIEVE"
    ANSWER_REGENERATE = "ANSWER_REGENERATE"
    CONTEXT_IMPROVEMENT = "CONTEXT_IMPROVEMENT"
    RETRY_EXHAUSTED = "RETRY_EXHAUSTED"


@dataclass(frozen=True)
class HealingStep:
    """Record of one healing action taken during the self-healing loop."""

    attempt: int
    action: HealingAction
    failure_category: failure_classifier.RetrievalFailureCategory | None = None
    details: str = ""


@dataclass(frozen=True)
class RagSource:
    """Source metadata for one retrieved chunk backing an answer."""

    document_id: uuid.UUID
    chunk_id: uuid.UUID
    chunk_index: int
    page_number: int | None
    score: float | None
    section: str | None = None
    section_heading: str | None = None


@dataclass(frozen=True)
class RagAnswer:
    """A generated answer plus the chunks it was grounded in.

    ``retrieval_grading`` reports whether the retrieved evidence met the
    similarity threshold; ``llm_relevance`` adds per-chunk semantic relevance
    judgements.

    For insufficient evidence, Phase 4 produces a ``rewritten_query`` for a
    later re-retrieval phase (Phase 4 Step 3).

    Phase 6 adds self-healing metadata:
    - ``healed``: True when recovery succeeded after an initial failure.
    - ``attempts``: Total attempts made (initial + retries).
    - ``healing_steps``: List of healing actions taken.
    - ``grounding_score``: Phase 5 grounding evaluation score [0, 1].
    - ``retry_exhausted``: True when all retries were used without success.
    """

    answer: str
    sources: list[RagSource] = field(default_factory=list)
    retrieval_grading: similarity_grader.RetrievalGrading | None = None
    llm_relevance: llm_grader.LlmRetrievalGrading | None = None
    rewritten_query: str | None = None
    failure_category: failure_classifier.RetrievalFailureCategory | None = None
    healed: bool = False
    attempts: int = 1
    healing_steps: list[HealingStep] = field(default_factory=list)
    grounding_score: float | None = None
    retry_exhausted: bool = False
    query_intent: query_intent.QueryIntent | None = None
    retrieval_decision: RetrievalDecision | None = None
    evidence_coverage: float | None = None
    answer_quality: answer_quality.AnswerQualityResult | None = None


_INSUFFICIENT_EVIDENCE_ANSWER = (
    "I couldn't find enough relevant information in the provided documents "
    "to answer this question reliably."
)


def _ensure_processed_document(db: DbSession, session_id: uuid.UUID) -> None:
    """Raise if the session has no PROCESSED document to query against."""

    count = db.scalar(
        select(func.count())
        .select_from(Document)
        .where(
            Document.session_id == session_id,
            Document.status == DocumentStatus.PROCESSED,
        )
    ) or 0
    if count == 0:
        raise NoProcessedDocumentError(
            f"Session {session_id} has no processed document to query"
        )


def _build_sources(chunks: list) -> list[RagSource]:
    """Convert retrieved chunks to RagSource list."""
    return [
        RagSource(
            document_id=chunk.document_id,
            chunk_id=chunk.chunk_id,
            chunk_index=chunk.chunk_index,
            page_number=chunk.page_number,
            score=chunk.score,
            section=getattr(chunk, "section", None),
            section_heading=getattr(chunk, "section_heading", None),
        )
        for chunk in chunks
    ]


def _record_healing_step(
    healing_steps: list[HealingStep],
    attempt: int,
    action: HealingAction,
    failure_category: failure_classifier.RetrievalFailureCategory | None = None,
    details: str = "",
) -> list[HealingStep]:
    """Return a new list with the healing step appended."""
    new_step = HealingStep(
        attempt=attempt,
        action=action,
        failure_category=failure_category,
        details=details,
    )
    return [*healing_steps, new_step]


def answer_question(
    db: DbSession,
    session_id: uuid.UUID,
    question: str,
) -> RagAnswer:
    """Answer ``question`` against the processed documents in ``session_id``.

    Implements a bounded self-healing loop (Phase 6):
    1. Retrieve evidence for the current query.
    2. Grade retrieval (similarity + LLM relevance).
    3. If insufficient: rewrite query, re-retrieve (bounded by MAX_RAG_RETRIES).
    4. If sufficient: build context, generate answer.
    5. Grade grounding (Phase 5).
    6. If grounding fails: improve query/context, re-retrieve, regenerate (bounded).
    7. Return answer or controlled failure when retries exhausted.

    Returns the answer and its sources plus self-healing metadata.

    Raises ``SessionNotFoundError`` for an unknown session,
    ``NoProcessedDocumentError`` when nothing is searchable,
    ``RetrievalError`` on a retrieval/database failure, and ``LLMError`` /
    ``LLMConfigError`` on generation failure.
    """

    metrics = get_metrics()
    metrics.rag_requests_total.increment()
    with timer(metrics.rag_request_duration_seconds):
        return _run_query(db, session_id, question)


def _run_query(db: DbSession, session_id: uuid.UUID, question: str) -> RagAnswer:
    metrics = get_metrics()
    session = session_service.get_active_session(db, session_id)

    # An empty/blank question is rejected by the request schema, but guard here
    # so the service is safe to call directly too.
    if not question or not question.strip():
        raise ValueError("question must not be empty")

    _ensure_processed_document(db, session_id)
    # A query is an interaction: extend the session's rolling expiry.
    session_service.touch_session(db, session)

    original_question = question.strip()
    intent = query_intent.classify_intent(original_question)
    target_sections = query_intent.target_sections_for_intent(intent, original_question)
    current_query = original_question
    max_retries = settings.max_rag_retries
    healing_steps: list[HealingStep] = []
    final_answer: str | None = None
    final_sources: list[RagSource] = []
    final_retrieval_grading: similarity_grader.RetrievalGrading | None = None
    final_llm_relevance: llm_grader.LlmRetrievalGrading | None = None
    final_rewritten_query: str | None = None
    final_failure_category: failure_classifier.RetrievalFailureCategory | None = None
    final_grounding_score: float | None = None
    final_retrieval_decision: RetrievalDecision | None = None
    final_evidence_coverage: float | None = None
    final_answer_quality: answer_quality.AnswerQualityResult | None = None
    retry_exhausted = False
    attempt_count = 0

    logger.info("query intent classified intent=%s", intent.value)

    # Loop: attempt 0 = initial, attempt 1..max_retries = retries
    for attempt in range(max_retries + 1):
        attempt_count += 1
        if attempt:
            metrics.rag_retry_count_total.increment()
        logger.info(
            "self-healing attempt=%d max_retries=%d",
            attempt,
            max_retries,
        )

        # --- Retrieval ---
        try:
            with timer(metrics.rag_retrieval_latency_seconds):
                if target_sections:
                    retrieved_chunks = retriever.retrieve_with_sections(
                        db,
                        session_id,
                        current_query,
                        top_k=settings.rag_top_k,
                        sections=target_sections,
                        max_combined=settings.rag_max_combined_chunks,
                    )
                else:
                    reference_terms = query_intent.extract_reference_terms(current_query)
                    if reference_terms:
                        retrieved_chunks = retriever.retrieve_with_terms(
                            db,
                            session_id,
                            current_query,
                            top_k=settings.rag_top_k,
                            terms=reference_terms,
                            max_combined=settings.rag_max_combined_chunks,
                        )
                    else:
                        retrieved_chunks = retriever.retrieve(
                            db, session_id, current_query, top_k=settings.rag_top_k
                        )
        except Exception as exc:
            logger.error(
                "retrieval failed session_id=%s attempt=%d error=%s",
                session_id,
                attempt,
                type(exc).__name__,
            )
            raise RetrievalError("Document retrieval failed.") from exc

        # --- Retrieval Grading (batched: 1 LLM call per attempt) ---
        with timer(metrics.rag_grading_latency_seconds):
            retrieval_grading = similarity_grader.grade_retrieval(retrieved_chunks)
            llm_relevance = llm_grader.grade_relevance(
                current_query, retrieved_chunks, intent=intent
            )
        current_sources = _build_sources(retrieved_chunks)

        # --- Check Retrieval Sufficiency ---
        # Hybrid sufficiency strategy:
        # - Similarity grading provides the primary signal
        # - LLM relevance can rescue similarity-insufficient retrieval when
        #   meaningful relevant evidence is identified
        # - NO_RESULTS is always a hard failure
        #
        # Decision order:
        #   1. NO_RESULTS  → hard failure, no rewrite
        #   2. Similarity sufficient → generate answer
        #   3. LLM relevance has meaningful evidence → generate answer (rescued)
        #   4. Otherwise → rewrite query, re-retrieve, retry

        # Classify the failure (used for NO_RESULTS check and healing metadata)
        if attempt == 0:
            failure_category = failure_classifier.classify_initial_failure(
                chunks=retrieved_chunks,
                retrieval_grading=retrieval_grading,
                llm_relevance=llm_relevance,
            )
        else:
            failure_category = failure_classifier.classify_retry_failure(
                chunks=retrieved_chunks,
                retrieval_grading=retrieval_grading,
                llm_relevance=llm_relevance,
            )

        # --- 1. NO_RESULTS is a hard failure: nothing was retrieved at all.
        # Rewriting against an empty result set cannot help, so skip rewriting
        # and the second retrieval entirely: controlled insufficient-evidence
        # response, no generation.
        evidence_coverage = (
            round(llm_relevance.relevant_count / len(retrieved_chunks), 4)
            if retrieved_chunks
            else 0.0
        )

        if failure_category is failure_classifier.RetrievalFailureCategory.NO_RESULTS:
            metrics.record_failure(failure_category.value)
            # Persist metadata before breaking so the final response carries
            # the correct classification instead of falling back to the
            # default INSUFFICIENT_EVIDENCE at the bottom of the function.
            final_failure_category = failure_category
            final_retrieval_grading = retrieval_grading
            final_llm_relevance = llm_relevance
            final_sources = current_sources
            final_retrieval_decision = RetrievalDecision.INSUFFICIENT
            final_evidence_coverage = 0.0
            healing_steps = _record_healing_step(
                healing_steps,
                attempt=attempt_count,
                action=HealingAction.RETRY_EXHAUSTED,
                failure_category=failure_category,
                details="No results retrieved; query rewrite skipped",
            )
            retry_exhausted = True
            break

        # --- 2. Similarity sufficient → generate answer
        retrieval_decision = RetrievalDecision.INSUFFICIENT
        rewrite_reason = f"Retrieval insufficient: {retrieval_grading.reason}"
        if retrieval_grading.sufficient:
            retrieval_decision = RetrievalDecision.SIMILARITY_PASSED

        # --- 3. LLM relevance can rescue similarity-insufficient retrieval
        # when meaningful relevant evidence is identified. For multi-part /
        # analytical intents, require multi-chunk coverage when multiple chunks
        # were retrieved so a single weak hit triggers query rewriting first.
        elif llm_relevance.has_relevant_evidence:
            min_required = (
                min(2, len(retrieved_chunks))
                if query_intent.requires_stronger_evidence(intent)
                else 1
            )
            if llm_relevance.relevant_count >= min_required:
                failure_category = None  # retrieval rescued; treat as sufficient
                retrieval_decision = RetrievalDecision.LLM_RESCUED
            else:
                rewrite_reason = (
                    f"LLM marked {llm_relevance.relevant_count} of "
                    f"{len(retrieved_chunks)} chunks relevant; "
                    f"minimum {min_required} required for {intent.value} "
                    "after similarity fell below threshold"
                )

        # Record the failure metadata (preserved in final response)
        # Note: final_failure_category is set AFTER rescue check so rescued
        # retrievals get failure_category=None in the final response.
        final_failure_category = failure_category
        final_retrieval_grading = retrieval_grading
        final_llm_relevance = llm_relevance
        final_sources = current_sources
        final_retrieval_decision = retrieval_decision
        final_evidence_coverage = evidence_coverage

        # --- 4. Neither similarity nor LLM relevance is sufficient → heal
        if failure_category is not None:
            metrics.record_failure(failure_category.value)
            # If we've exhausted retries, stop
            if attempt >= max_retries:
                healing_steps = _record_healing_step(
                    healing_steps,
                    attempt=attempt_count,
                    action=HealingAction.RETRY_EXHAUSTED,
                    failure_category=failure_category,
                    details="Max retries reached for retrieval failure",
                )
                retry_exhausted = True
                break

            # --- Healing: Rewrite Query ---
            healing_steps = _record_healing_step(
                healing_steps,
                attempt=attempt_count,
                action=HealingAction.QUERY_REWRITE,
                failure_category=failure_category,
                details=rewrite_reason,
            )

            rewritten_query = query_rewriter.rewrite_query(
                current_query,
                chunks=retrieved_chunks,
                retrieval_grading=retrieval_grading,
                llm_relevance=llm_relevance,
            )

            if not isinstance(rewritten_query, str) or not rewritten_query.strip():
                healing_steps = _record_healing_step(
                    healing_steps,
                    attempt=attempt_count,
                    action=HealingAction.RETRY_EXHAUSTED,
                    failure_category=failure_category,
                    details="Query rewrite failed or produced empty output",
                )
                retry_exhausted = True
                break

            rewritten_query = rewritten_query.strip()
            final_rewritten_query = rewritten_query

            healing_steps = _record_healing_step(
                healing_steps,
                attempt=attempt_count,
                action=HealingAction.RE_RETRIEVE,
                failure_category=failure_category,
                details=f"Rewritten query: {rewritten_query}",
            )

            current_query = rewritten_query
            continue

        # --- Retrieval Sufficient: Generate Answer ---
        relevant_ids = {
            judgement.chunk_id
            for judgement in llm_relevance.judgements
            if judgement.relevant
        }
        # Ensure section-targeted chunks remain included in context even when
        # their dense cosine similarity scores are lower than unrelated chunks.
        if target_sections:
            target_set = set(target_sections)
            targeted_ids = {
                chunk.chunk_id
                for chunk in retrieved_chunks
                if (chunk.section or "") in target_set
            }
            if relevant_ids:
                relevant_ids = relevant_ids | targeted_ids
            elif targeted_ids:
                relevant_ids = targeted_ids

        selected_chunks = context_builder.select_chunks(
            retrieved_chunks,
            deduplicate=True,
            sort_by_page=query_intent.prefers_page_order(intent),
            relevant_chunk_ids=relevant_ids or None,
            max_chars=_MAX_CONTEXT_CHARS,
        )

        evidence_incomplete = False
        if target_sections:
            expected_count = retriever.vector_store.count_by_sections(
                db, session_id=session_id, sections=target_sections
            )
            included_count = sum(
                1 for c in selected_chunks if (c.section or "") in set(target_sections)
            )
            evidence_incomplete = expected_count > included_count

        has_section_metadata = any(
            (getattr(chunk, "section", None) or "") in MEANINGFUL_SECTION_VALUES
            for chunk in selected_chunks
        )
        is_experience_or_projects = intent in (
            query_intent.QueryIntent.EXPERIENCE,
            query_intent.QueryIntent.PROJECTS,
        )
        if has_section_metadata or is_experience_or_projects:
            context = context_builder.build_context(
                selected_chunks,
                include_section_headers=True,
                group_by_section=is_experience_or_projects,
            )
        else:
            context = context_builder.build_context(selected_chunks)
        try:
            # Always use the original user question for generation,
            # not the potentially rewritten query.
            with timer(metrics.rag_generation_latency_seconds):
                if (
                    intent is query_intent.QueryIntent.GENERAL
                    and not has_section_metadata
                    and not evidence_incomplete
                ):
                    answer = generator.generate_answer(original_question, context)
                else:
                    answer = generator.generate_answer(
                        original_question,
                        context,
                        intent=intent,
                        section_aware=has_section_metadata,
                        evidence_incomplete=evidence_incomplete,
                    )
        except Exception as exc:
            logger.error(
                "generation failed session_id=%s attempt=%d error=%s",
                session_id,
                attempt,
                type(exc).__name__,
            )
            raise

        # --- Grounding Evaluation (Phase 5) ---
        # Always judge grounding against the user's original question, not
        # the rewritten retrieval query.
        with timer(metrics.rag_grounding_latency_seconds):
            grounding_result = grounding.grade_grounding(
                original_question, context, answer
            )
        final_grounding_score = grounding_result.score

        if not grounding_result.parse_failed and grounding_result.score >= settings.grounding_threshold:
            # Success: grounded answer
            final_answer = answer
            final_sources = current_sources
            final_retrieval_grading = retrieval_grading
            final_llm_relevance = llm_relevance
            final_retrieval_decision = retrieval_decision
            final_evidence_coverage = evidence_coverage
            final_answer_quality = answer_quality.evaluate_answer_quality(
                original_question,
                answer,
                intent,
                evidence_incomplete=evidence_incomplete,
            )
            break

        # --- Grounding Failure: Healing ---
        final_failure_category = None  # Retrieval was sufficient; failure is grounding
        final_retrieval_grading = retrieval_grading
        final_llm_relevance = llm_relevance
        final_sources = current_sources
        metrics.record_failure("LOW_GROUNDING")

        # Record grounding failure
        healing_steps = _record_healing_step(
            healing_steps,
            attempt=attempt_count,
            action=HealingAction.ANSWER_REGENERATE,
            details=f"Grounding score {grounding_result.score:.2f} below threshold {settings.grounding_threshold}",
        )

        if attempt >= max_retries:
            healing_steps = _record_healing_step(
                healing_steps,
                attempt=attempt_count,
                action=HealingAction.RETRY_EXHAUSTED,
                details="Max retries reached for grounding failure",
            )
            retry_exhausted = True
            break

        # Healing: Improve context by rewriting query and re-retrieving
        healing_steps = _record_healing_step(
            healing_steps,
            attempt=attempt_count,
            action=HealingAction.CONTEXT_IMPROVEMENT,
            details="Grounding failure; rewriting query to improve retrieval",
        )

        rewritten_query = query_rewriter.rewrite_query(
            current_query,
            chunks=retrieved_chunks,
            retrieval_grading=retrieval_grading,
            llm_relevance=llm_relevance,
        )

        if not isinstance(rewritten_query, str) or not rewritten_query.strip():
            healing_steps = _record_healing_step(
                healing_steps,
                attempt=attempt_count,
                action=HealingAction.RETRY_EXHAUSTED,
                details="Query rewrite failed during grounding recovery",
            )
            retry_exhausted = True
            break

        rewritten_query = rewritten_query.strip()
        final_rewritten_query = rewritten_query

        healing_steps = _record_healing_step(
            healing_steps,
            attempt=attempt_count,
            action=HealingAction.RE_RETRIEVE,
            details=f"Rewritten query for grounding recovery: {rewritten_query}",
        )

        current_query = rewritten_query
        continue

    # --- Final Result Construction ---
    if final_answer is None:
        final_answer = _INSUFFICIENT_EVIDENCE_ANSWER
        final_failure_category = final_failure_category or failure_classifier.RetrievalFailureCategory.INSUFFICIENT_EVIDENCE

    healed = len(healing_steps) > 0 and not retry_exhausted
    if healed:
        metrics.rag_healing_count_total.increment()

    return RagAnswer(
        answer=final_answer,
        sources=final_sources,
        retrieval_grading=final_retrieval_grading,
        llm_relevance=final_llm_relevance,
        rewritten_query=final_rewritten_query,
        failure_category=final_failure_category,
        healed=healed,
        attempts=attempt_count,
        healing_steps=healing_steps,
        grounding_score=final_grounding_score,
        retry_exhausted=retry_exhausted,
        query_intent=intent,
        retrieval_decision=final_retrieval_decision,
        evidence_coverage=final_evidence_coverage,
        answer_quality=final_answer_quality,
    )
