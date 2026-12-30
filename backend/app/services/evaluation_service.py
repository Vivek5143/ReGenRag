"""Service layer for persistent RAGAS evaluation datasets, runs, and reports.

Reuses the existing ``rag_service.answer_question()`` pipeline and stores all
results in PostgreSQL via SQLAlchemy so evaluation history survives session
expiry and application restarts. Zero automatic evaluation runs occur on
normal chatbot queries.
"""

from __future__ import annotations

import csv
import io
import time
import uuid
from collections.abc import Callable
from typing import Any

from sqlalchemy import func, select
from sqlalchemy.orm import Session as DbSession

from app.core.config import settings
from app.core.exceptions import (
    AccessError,
    DocumentNotFoundError,
    NoProcessedDocumentError,
    SessionNotActiveError,
    SessionNotFoundError,
    EvaluationNotFoundError,
    EvaluationValidationError,
)
from app.core.logging import get_logger
from app.db.enums import (
    DocumentStatus,
    SessionStatus,
    EvaluationCategory,
    EvaluationResultStatus,
    EvaluationRunStatus,
    QuestionReviewStatus,
)
from app.db.models.document import Document
from app.db.models.document_chunk import DocumentChunk
from app.db.models.evaluation import (
    EvaluationDataset,
    EvaluationQuestion,
    EvaluationResult,
    EvaluationRun,
)
from app.db.models.session import Session, utcnow
from app.db.ownership import scope_workspace
from app.evaluation import ragas_adapter
from app.generation.rate_limit import evaluation_wait_budget, is_rate_limit_error
from app.generation import llm as llm_module
from app.services import rag_service, session_service

logger = get_logger(__name__)


def _avg(values: list[float | None]) -> float | None:
    present = [v for v in values if v is not None]
    if not present:
        return None
    return round(sum(present) / len(present), 4)


def _delta(candidate: float | None, baseline: float | None) -> float | None:
    if candidate is None or baseline is None:
        return None
    return round(candidate - baseline, 4)


def _is_rate_limit_error(message: str | None) -> bool:
    return is_rate_limit_error(message)


def _retryable(row: EvaluationResult) -> bool:
    if row.status == EvaluationResultStatus.PARTIAL:
        # Missing reference data is an intentional skip, not a failed metric.
        return any(not error.startswith("Skipped:") for error in (row.metric_errors or {}).values())
    return row.status in (
        EvaluationResultStatus.FAILED, EvaluationResultStatus.SKIPPED, EvaluationResultStatus.PENDING,
    )


def compute_run_counters(run: EvaluationRun) -> dict[str, Any]:
    """Compute exact execution counters directly from persisted result rows.

    ``SKIPPED`` and ``PENDING`` questions are NEVER counted as processed or
    succeeded. Works accurately even for historical runs created before resume
    support existed.
    """
    results = list(run.results or [])
    succeeded = sum(
        1
        for r in results
        if r.status in (EvaluationResultStatus.COMPLETED, EvaluationResultStatus.PARTIAL)
    )
    failed = sum(1 for r in results if r.status == EvaluationResultStatus.FAILED)
    skipped = sum(1 for r in results if r.status == EvaluationResultStatus.SKIPPED)
    pending_rows = sum(1 for r in results if r.status == EvaluationResultStatus.PENDING)
    total = max(run.total_questions, len(results))
    processed = succeeded + failed
    uncreated = max(0, total - len(results))
    pending = pending_rows + uncreated
    rate_limited = _is_rate_limit_error(run.error_message) or any(
        _is_rate_limit_error(r.error_message)
        or _is_rate_limit_error(" ".join((r.metric_errors or {}).values()))
        for r in results
    )
    can_resume = run.status != EvaluationRunStatus.RUNNING and any(map(_retryable, results))
    return {
        "total_questions": total,
        "processed_questions": processed,
        "succeeded_questions": succeeded,
        "failed_questions": failed,
        "skipped_questions": skipped,
        "pending_questions": pending,
        "rate_limited": rate_limited,
        "can_resume": can_resume,
    }


# ---------------------------------------------------------------------------
# Dataset CRUD
# ---------------------------------------------------------------------------


def create_dataset(
    db: DbSession,
    *,
    name: str,
    description: str | None = None,
    document_id: uuid.UUID | None = None,
    session_id: uuid.UUID | None = None,
) -> EvaluationDataset:
    dataset = EvaluationDataset(
        owner_id=db.info.get("owner_id"),
        name=name.strip(),
        description=description,
        document_id=document_id,
        session_id=session_id,
    )
    db.add(dataset)
    db.commit()
    db.refresh(dataset)
    return dataset


def list_datasets(db: DbSession) -> list[tuple[EvaluationDataset, int, int]]:
    datasets = db.scalars(
        select(EvaluationDataset).order_by(EvaluationDataset.created_at.desc())
    ).all()
    q_counts = dict(
        db.execute(
            select(EvaluationQuestion.dataset_id, func.count())
            .group_by(EvaluationQuestion.dataset_id)
        ).all()
    )
    r_counts = dict(
        db.execute(
            select(EvaluationRun.dataset_id, func.count())
            .group_by(EvaluationRun.dataset_id)
        ).all()
    )
    return [(d, int(q_counts.get(d.id, 0)), int(r_counts.get(d.id, 0))) for d in datasets]


def get_dataset(db: DbSession, dataset_id: uuid.UUID) -> EvaluationDataset:
    dataset = db.get(EvaluationDataset, dataset_id)
    if dataset is None:
        raise EvaluationNotFoundError(f"Evaluation dataset {dataset_id} not found")
    return dataset


def update_dataset(
    db: DbSession,
    dataset_id: uuid.UUID,
    *,
    name: str | None = None,
    description: str | None = None,
    document_id: uuid.UUID | None = None,
    session_id: uuid.UUID | None = None,
    fields_set: set[str] | None = None,
) -> EvaluationDataset:
    dataset = get_dataset(db, dataset_id)
    fs = fields_set if fields_set is not None else set()
    if name is not None:
        dataset.name = name.strip()
    if "description" in fs or description is not None:
        dataset.description = description
    if "document_id" in fs or document_id is not None:
        dataset.document_id = document_id
    if "session_id" in fs or session_id is not None:
        dataset.session_id = session_id
    db.commit()
    db.refresh(dataset)
    return dataset


def delete_dataset(db: DbSession, dataset_id: uuid.UUID) -> None:
    dataset = get_dataset(db, dataset_id)
    if any(run.status == EvaluationRunStatus.RUNNING for run in dataset.runs):
        raise EvaluationValidationError("Wait for the running evaluation before deleting its dataset.")
    db.delete(dataset)
    db.commit()


# ---------------------------------------------------------------------------
# Question CRUD
# ---------------------------------------------------------------------------


def add_question(
    db: DbSession,
    dataset_id: uuid.UUID,
    *,
    question: str,
    reference_answer: str | None = None,
    reference_contexts: list[str] | None = None,
    document_id: uuid.UUID | None = None,
    session_id: uuid.UUID | None = None,
    source_pages: list[int] | None = None,
    expected_key_facts: list[str] | None = None,
    category: EvaluationCategory = EvaluationCategory.FACTUAL_EXTRACTION,
    difficulty: str | None = None,
    metadata: dict[str, Any] | None = None,
) -> EvaluationQuestion:
    get_dataset(db, dataset_id)
    item = EvaluationQuestion(
        dataset_id=dataset_id,
        question=question.strip(),
        reference_answer=reference_answer,
        reference_contexts=reference_contexts,
        document_id=document_id,
        session_id=session_id,
        source_pages=source_pages,
        expected_key_facts=expected_key_facts,
        category=category,
        difficulty=difficulty,
        meta=metadata,
    )
    db.add(item)
    db.commit()
    db.refresh(item)
    return item


def get_question(db: DbSession, question_id: uuid.UUID) -> EvaluationQuestion:
    item = db.get(EvaluationQuestion, question_id)
    if item is None:
        raise EvaluationNotFoundError(f"Evaluation question {question_id} not found")
    return item


def update_question(
    db: DbSession,
    question_id: uuid.UUID,
    updates: dict[str, Any],
) -> EvaluationQuestion:
    item = get_question(db, question_id)
    for key, value in updates.items():
        if key == "metadata":
            item.meta = value
        elif key == "question" and isinstance(value, str):
            item.question = value.strip()
        elif hasattr(item, key):
            setattr(item, key, value)
    db.commit()
    db.refresh(item)
    return item


def review_question(
    db: DbSession,
    question_id: uuid.UUID,
    *,
    review_status: QuestionReviewStatus,
    edits: dict[str, Any] | None = None,
    reviewer_notes: str | None = None,
) -> EvaluationQuestion:
    item = get_question(db, question_id)
    if edits:
        for key, value in edits.items():
            if key == "question" and isinstance(value, str):
                item.question = value.strip()
            elif hasattr(item, key):
                setattr(item, key, value)
    item.review_status = review_status
    if reviewer_notes is not None:
        item.reviewer_notes = reviewer_notes
    db.commit()
    db.refresh(item)
    return item


def bulk_review_questions(
    db: DbSession,
    dataset_id: uuid.UUID,
    *,
    question_ids: list[uuid.UUID],
    review_status: QuestionReviewStatus,
    reviewer_notes: str | None = None,
) -> int:
    get_dataset(db, dataset_id)
    rows = list(
        db.scalars(
            select(EvaluationQuestion).where(
                EvaluationQuestion.dataset_id == dataset_id,
                EvaluationQuestion.id.in_(question_ids),
            )
        ).all()
    )
    for row in rows:
        row.review_status = review_status
        if reviewer_notes is not None:
            row.reviewer_notes = reviewer_notes
    db.commit()
    return len(rows)


def delete_question(db: DbSession, question_id: uuid.UUID) -> None:
    item = get_question(db, question_id)
    if db.scalar(select(EvaluationRun.id).where(
        EvaluationRun.dataset_id == item.dataset_id, EvaluationRun.status == EvaluationRunStatus.RUNNING,
    ).limit(1)):
        raise EvaluationValidationError("Wait for the evaluation before deleting a question.")
    db.delete(item)
    db.commit()


# ---------------------------------------------------------------------------
# Run Execution (on-demand; reuses existing rag_service.answer_question)
# ---------------------------------------------------------------------------


_SELECT_PDF = (
    "Upload the source PDF in the workspace if needed, then refresh the dashboard "
    "and select the processed PDF under Target Document before running or resuming."
)
_SESSION_LOST = "The evaluation session expired, was closed, or lost its document. " + _SELECT_PDF

# Per-question targets retain multi-session datasets when there is no run override.
_Targets = dict[uuid.UUID, tuple[uuid.UUID, uuid.UUID | None]]


def available_documents(
    db: DbSession, session_id: uuid.UUID | None = None,
) -> list[tuple[Document, int]]:
    """Only offer processed documents with usable vectors in a live session."""
    query = (
        select(Document, func.count(DocumentChunk.id))
        .join(Session, Session.id == Document.session_id)
        .join(DocumentChunk, DocumentChunk.document_id == Document.id)
        .where(
            Session.status == SessionStatus.ACTIVE,
            Session.expires_at > utcnow(),
            Document.status == DocumentStatus.PROCESSED,
            DocumentChunk.embedding.is_not(None),
        )
        .group_by(Document.id)
        .order_by(Document.created_at.desc())
    )
    if session_id is not None:
        query = query.where(Document.session_id == session_id)
    return [(doc, count) for doc, count in db.execute(query)]


def _prepare_targets(
    db: DbSession,
    dataset: EvaluationDataset,
    questions: list[EvaluationQuestion],
    session_id: uuid.UUID | None,
    document_id: uuid.UUID | None,
) -> _Targets:
    """Validate every retrieval target before creating or changing a run."""
    targets: _Targets = {}
    for question in questions:
        original_session = question.session_id or dataset.session_id
        sid = session_id or original_session
        if sid is None:
            raise EvaluationValidationError("No session was selected. " + _SELECT_PDF)
        # A new session gets a new document ID on re-upload. Never carry the
        # imported PDF's ID into a different session or mutate the benchmark.
        doc_id = document_id
        if doc_id is None and sid == original_session:
            doc_id = question.document_id
            if doc_id is None and dataset.session_id in (None, sid):
                doc_id = dataset.document_id
        targets[question.id] = (sid, doc_id)

    eligible_by_session: dict[uuid.UUID, set[uuid.UUID]] = {}
    for sid in sorted({sid for sid, _ in targets.values()}):
        try:
            session = session_service.get_active_session(db, sid)
        except (SessionNotFoundError, SessionNotActiveError) as exc:
            raise EvaluationValidationError(_SESSION_LOST) from exc
        eligible = {doc.id for doc, _ in available_documents(db, sid)}
        if not eligible:
            raise EvaluationValidationError("This session has no indexed PDF. " + _SELECT_PDF)
        eligible_by_session[sid] = eligible
        session_service.record_activity(session)
    for qid, (sid, doc_id) in targets.items():
        eligible = eligible_by_session[sid]
        if doc_id is not None and doc_id not in eligible:
            raise EvaluationValidationError(
                "The selected PDF is unavailable in this session. " + _SELECT_PDF
            )
        if doc_id is None and len(eligible) == 1:
            targets[qid] = (sid, next(iter(eligible)))
        elif doc_id is None and session_id is not None and dataset.document_id is not None:
            raise EvaluationValidationError("Multiple PDFs are available. " + _SELECT_PDF)
    return targets


def _single_target(targets: _Targets) -> tuple[uuid.UUID | None, uuid.UUID | None]:
    sessions = {sid for sid, _ in targets.values()}
    documents = {doc for _, doc in targets.values()}
    return (next(iter(sessions)) if len(sessions) == 1 else None,
            next(iter(documents)) if len(documents) == 1 else None)


def _load_retrieved_contexts(
    db: DbSession, session_id: uuid.UUID, sources: list[rag_service.RagSource],
) -> tuple[list[str], list[dict[str, Any]], list[dict[str, Any]]]:
    """Fetch exact chunk texts + build serializable context/citation snapshots."""
    chunk_ids = [s.chunk_id for s in sources]
    chunk_map: dict[uuid.UUID, DocumentChunk] = {}
    if chunk_ids:
        rows = db.scalars(
            select(DocumentChunk)
            .join(Document, Document.id == DocumentChunk.document_id)
            .where(Document.session_id == session_id, DocumentChunk.id.in_(chunk_ids))
        ).all()
        chunk_map = {row.id: row for row in rows}
        if any(s.chunk_id not in chunk_map or chunk_map[s.chunk_id].document_id != s.document_id
               for s in sources):
            raise DocumentNotFoundError(_SESSION_LOST)

    texts: list[str] = []
    context_records: list[dict[str, Any]] = []
    citations: list[dict[str, Any]] = []
    for s in sources:
        row = chunk_map.get(s.chunk_id)
        content = row.content if row is not None else ""
        if content:
            texts.append(content)
        context_records.append(
            {
                "chunk_id": str(s.chunk_id),
                "document_id": str(s.document_id),
                "chunk_index": s.chunk_index,
                "page_number": s.page_number,
                "section": s.section,
                "section_heading": s.section_heading,
                "score": s.score,
                "content": content,
            }
        )
        citations.append(
            {
                "document_id": str(s.document_id),
                "chunk_id": str(s.chunk_id),
                "page_number": s.page_number,
                "section": s.section,
                "score": s.score,
            }
        )
    return texts, context_records, citations


def _recompute_run_aggregates(db: DbSession, run: EvaluationRun, *, final: bool = False) -> None:
    """Recompute exact counters, individual metric averages, and run status."""
    db.flush()
    db.refresh(run)
    results = list(run.results)
    counters = compute_run_counters(run)

    run.avg_context_precision = _avg([r.context_precision for r in results])
    run.avg_context_recall = _avg([r.context_recall for r in results])
    run.avg_faithfulness = _avg([r.faithfulness for r in results])
    run.avg_answer_relevancy = _avg([r.answer_relevancy for r in results])
    # Store truly processed count (succeeded + failed), NEVER counting skipped.
    run.completed_questions = counters["processed_questions"]
    run.succeeded_questions = counters["succeeded_questions"]
    run.failed_questions = counters["failed_questions"]

    if final:
        run.completed_at = utcnow()
        succ = counters["succeeded_questions"]
        fail = counters["failed_questions"]
        skip = counters["skipped_questions"]
        pend = counters["pending_questions"]
        if succ == 0 and (fail > 0 or skip > 0):
            run.status = EvaluationRunStatus.FAILED
        elif pend > 0 or any(map(_retryable, results)):
            run.status = EvaluationRunStatus.PARTIAL
        else:
            run.status = EvaluationRunStatus.COMPLETED
            run.error_message = None


def _evaluate_pending_results(
    db: DbSession,
    run: EvaluationRun,
    result_rows: list[EvaluationResult],
    targets: _Targets,
    *,
    stop_on_rate_limit: bool,
) -> EvaluationRun:
    """Keep retrieval sessions live only for this synchronous execution."""
    with (
        session_service.evaluation_activity(db, {sid for sid, _ in targets.values()}),
        evaluation_wait_budget(settings.ragas_timeout_seconds),
    ):
        return _score_rows(db, run, result_rows, targets, stop_on_rate_limit)


def _score_rows(
    db: DbSession, run: EvaluationRun, result_rows: list[EvaluationResult],
    targets: _Targets, stop_on_rate_limit: bool,
) -> EvaluationRun:
    stop_reason: str | None = None
    for idx, res_row in enumerate(result_rows):
        if stop_reason:
            if res_row.status == EvaluationResultStatus.PENDING:
                res_row.status = EvaluationResultStatus.SKIPPED
                res_row.error_message = stop_reason
            continue

        if idx > 0 and settings.ragas_inter_question_delay_seconds > 0:
            time.sleep(settings.ragas_inter_question_delay_seconds)

        t0 = time.monotonic()
        try:
            if res_row.generated_answer:
                # Re-score only missing metrics against the original answer and
                # evidence. A fresh RAG pass could invalidate successful scores.
                scores = ragas_adapter.evaluate_sample(
                    question=res_row.question,
                    answer=res_row.generated_answer,
                    retrieved_contexts=[
                        record["content"] for record in (res_row.retrieved_contexts or [])
                        if record.get("content")
                    ],
                    reference_answer=res_row.reference_answer,
                    previous=ragas_adapter.RagasSampleScores(
                        context_precision=res_row.context_precision,
                        context_recall=res_row.context_recall,
                        faithfulness=res_row.faithfulness,
                        answer_relevancy=res_row.answer_relevancy,
                    ),
                )
            else:
                effective_session_id, doc_id = targets[res_row.question_id]
                if doc_id is not None and not db.scalar(
                    select(Document.id).where(
                        Document.id == doc_id, Document.session_id == effective_session_id,
                        Document.status == DocumentStatus.PROCESSED,
                    )
                ):
                    raise DocumentNotFoundError(_SESSION_LOST)
                rag_answer = rag_service.answer_question(
                    db, effective_session_id, res_row.question
                )
                context_texts, context_records, citations = _load_retrieved_contexts(
                    db, effective_session_id, rag_answer.sources
                )
                res_row.generated_answer = rag_answer.answer
                res_row.retrieved_contexts = context_records
                res_row.citations = citations
                res_row.rag_grounding_score = rag_answer.grounding_score
                res_row.rag_answer_quality_score = (
                    rag_answer.answer_quality.score
                    if rag_answer.answer_quality is not None
                    else None
                )
                res_row.rag_retrieval_decision = (
                    rag_answer.retrieval_decision.value
                    if rag_answer.retrieval_decision is not None
                    else None
                )
                res_row.rag_attempts = rag_answer.attempts
                # Persist the snapshot and release the read transaction before
                # waiting for remote metrics. A retry can reuse this exact answer.
                db.commit()
                scores = ragas_adapter.evaluate_sample(
                    question=res_row.question,
                    answer=rag_answer.answer,
                    retrieved_contexts=context_texts,
                    reference_answer=res_row.reference_answer,
                )

            res_row.context_precision = scores.context_precision
            res_row.context_recall = scores.context_recall
            res_row.faithfulness = scores.faithfulness
            res_row.answer_relevancy = scores.answer_relevancy
            res_row.metric_errors = scores.metric_errors or None
            res_row.error_message = None

            if scores.scored_count == 4:
                res_row.status = EvaluationResultStatus.COMPLETED
            elif scores.scored_count > 0:
                res_row.status = EvaluationResultStatus.PARTIAL
            else:
                res_row.status = EvaluationResultStatus.FAILED

            err_values = " ".join((scores.metric_errors or {}).values())
            if stop_on_rate_limit and _is_rate_limit_error(err_values):
                stop_reason = "Skipped after provider rate limit (HTTP 429) on an earlier question."
                run.error_message = (
                    "Stopped remaining questions after provider rate limit (HTTP 429)."
                )
        except Exception as exc:
            err_msg = f"{type(exc).__name__}: {exc}"
            if settings.app_env == "production":
                reason = "HTTP 429. Retry after the provider cooldown." if _is_rate_limit_error(err_msg) else (
                    "Evaluation failed. Retry this question or contact the operator."
                )
                err_msg = f"{type(exc).__name__}: {reason}"
            logger.warning(
                "evaluation question failed run_id=%s question_id=%s error=%s",
                run.id,
                res_row.question_id,
                type(exc).__name__,
            )
            if res_row.status != EvaluationResultStatus.PARTIAL:
                res_row.status = EvaluationResultStatus.FAILED
            res_row.error_message = err_msg
            if isinstance(exc, (SessionNotActiveError, SessionNotFoundError,
                                NoProcessedDocumentError, DocumentNotFoundError)):
                stop_reason = _SESSION_LOST
                run.error_message = _SESSION_LOST
                res_row.error_message = f"{type(exc).__name__}: {_SESSION_LOST}"
            elif stop_on_rate_limit and _is_rate_limit_error(err_msg):
                stop_reason = "Skipped after provider rate limit (HTTP 429) on an earlier question."
                run.error_message = (
                    "Stopped remaining questions after provider rate limit (HTTP 429)."
                )

        res_row.duration_ms = round((time.monotonic() - t0) * 1000, 2)
        _recompute_run_aggregates(db, run, final=False)
        db.commit()

    _recompute_run_aggregates(db, run, final=True)
    db.commit()
    db.refresh(run)
    return run


_Schedule = Callable[[Callable[[], None]], None]


def _reserve_worker(db: DbSession) -> bool:
    # The two-integer lock namespace is independent of the UUID session locks.
    return bool(db.scalar(select(func.pg_try_advisory_xact_lock(7321, 1))))


def _dispatch(
    db: DbSession, run: EvaluationRun, rows: list[EvaluationResult], targets: _Targets,
    stop_on_rate_limit: bool, schedule: _Schedule | None,
) -> EvaluationRun:
    """Claim capacity before publishing a run and hand off only IDs and immutable inputs."""
    bind = db.get_bind()
    owner = db.info.get("owner_id")
    lease = DbSession(bind=bind)
    handed_off = False
    try:
        if not _reserve_worker(lease):
            raise AccessError(409, "An evaluation is running. Wait for it to finish and retry.")
        run.background_job = True
        db.commit()
        db.refresh(run)
        if schedule is None:
            return _evaluate_pending_results(
                db, run, rows, targets, stop_on_rate_limit=stop_on_rate_limit,
            )

        run_id = run.id
        row_ids = [row.id for row in rows]

        def work() -> None:
            try:
                with DbSession(bind=bind, expire_on_commit=False) as worker:
                    scope_workspace(worker, owner)
                    current = worker.get(EvaluationRun, run_id)
                    if current is None:
                        return
                    by_id = {row.id: row for row in current.results}
                    _evaluate_pending_results(
                        worker, current, [by_id[key] for key in row_ids], targets,
                        stop_on_rate_limit=stop_on_rate_limit,
                    )
            except Exception as exc:
                # Polling repairs the interrupted state from the saved rows.
                logger.error("evaluation interrupted run_id=%s error=%s", run_id, type(exc).__name__)
            finally:
                lease.close()

        schedule(work)
        handed_off = True
        return run
    finally:
        if not handed_off:
            lease.close()


def _recover_interrupted(db: DbSession, run: EvaluationRun) -> None:
    """A disconnected worker loses its PostgreSQL lease even after a hard restart."""
    if not run.background_job or run.status != EvaluationRunStatus.RUNNING:
        return
    with DbSession(bind=db.get_bind()) as probe:
        if not _reserve_worker(probe):
            return
        db.refresh(run, with_for_update=True)
        if run.status == EvaluationRunStatus.RUNNING:
            run.error_message = "Evaluation interrupted. Resume to finish outstanding questions."
            _recompute_run_aggregates(db, run, final=True)
            db.commit()
            db.refresh(run)


def execute_evaluation_run(
    db: DbSession,
    *,
    dataset_id: uuid.UUID,
    session_id: uuid.UUID | None = None,
    document_id: uuid.UUID | None = None,
    question_ids: list[uuid.UUID] | None = None,
    approved_only: bool = True,
    stop_on_rate_limit: bool = True,
    schedule: _Schedule | None = None,
) -> EvaluationRun:
    """Run all selected dataset questions through ReGenRAG + RAGAS on demand.

    Only ``APPROVED`` questions are eligible by default so unreviewed
    AI-generated candidates never become ground truth automatically.
    """
    if not settings.ragas_enabled:
        raise EvaluationValidationError("RAGAS evaluation is disabled (RAGAS_ENABLED=false).")

    dataset = get_dataset(db, dataset_id)
    questions = list(dataset.questions)
    if question_ids:
        allowed = set(question_ids)
        questions = [q for q in questions if q.id in allowed]
    if approved_only:
        questions = [
            q for q in questions if q.review_status == QuestionReviewStatus.APPROVED
        ]
    if not questions:
        raise EvaluationValidationError(
            "No approved evaluation questions available to run. Review and approve questions first."
            if approved_only
            else "Evaluation dataset has no questions to run."
        )

    targets = _prepare_targets(db, dataset, questions, session_id, document_id)
    target_session_id, target_document_id = _single_target(targets)
    run = EvaluationRun(
        dataset_id=dataset.id,
        session_id=target_session_id,
        document_id=target_document_id,
        status=EvaluationRunStatus.RUNNING,
        provider=settings.llm_provider,
        model=llm_module.configured_models()["generation"],
        embedding_model=settings.embedding_model,
        rag_config={
            "rag_top_k": settings.rag_top_k,
            "rag_max_combined_chunks": settings.rag_max_combined_chunks,
            "retrieval_similarity_threshold": settings.retrieval_similarity_threshold,
            "grounding_threshold": settings.grounding_threshold,
            "llm_max_tokens": settings.llm_max_tokens,
            "ragas_max_tokens": settings.ragas_max_tokens,
            "ragas_answer_relevancy_strictness": settings.ragas_answer_relevancy_strictness,
            "llm_models": llm_module.configured_models(),
            "llm_fallback_provider": settings.llm_fallback_provider,
            "llm_fallback_model": settings.gemini_model if settings.llm_fallback_provider else None,
            "llm_max_concurrency": settings.llm_max_concurrency,
            "ragas_min_request_interval_seconds": settings.llm_request_delay_seconds,
            "ragas_rate_limit_max_retries": settings.llm_max_retries,
        },
        total_questions=len(questions),
        started_at=utcnow(),
    )
    db.add(run)
    db.flush()

    # Pre-create PENDING result rows so progress and resume are exact from start.
    result_rows: list[EvaluationResult] = []
    for q in questions:
        row = EvaluationResult(
            run_id=run.id,
            question_id=q.id,
            question=q.question,
            reference_answer=q.reference_answer,
            category=q.category.value,
            status=EvaluationResultStatus.PENDING,
        )
        db.add(row)
        result_rows.append(row)
    return _dispatch(db, run, result_rows, targets, stop_on_rate_limit, schedule)


def resume_evaluation_run(
    db: DbSession,
    run_id: uuid.UUID,
    *,
    session_id: uuid.UUID | None = None,
    document_id: uuid.UUID | None = None,
    question_ids: list[uuid.UUID] | None = None,
    stop_on_rate_limit: bool = True,
    schedule: _Schedule | None = None,
) -> EvaluationRun:
    """Retry selected failures in place, preserving completed questions and metrics."""
    if not settings.ragas_enabled:
        raise EvaluationValidationError("RAGAS evaluation is disabled (RAGAS_ENABLED=false).")

    # Serialize the state transition so competing resume requests cannot both
    # claim the same rows. Release the lock before making provider calls.
    run = db.get(EvaluationRun, run_id, with_for_update=True)
    if run is None:
        raise EvaluationNotFoundError(f"Evaluation run {run_id} not found")
    _recover_interrupted(db, run)
    if run.status == EvaluationRunStatus.RUNNING:
        raise EvaluationValidationError("Evaluation run is already running.")

    retry_rows = [row for row in run.results if _retryable(row)]
    if question_ids is not None:
        selected = set(question_ids)
        if not selected or not selected.issubset({row.question_id for row in retry_rows}):
            raise EvaluationValidationError("Select only retryable questions belonging to this run.")
        retry_rows = [row for row in retry_rows if row.question_id in selected]
    if not retry_rows:
        raise EvaluationValidationError("Evaluation run has no questions to resume.")

    # A metric-only retry uses the persisted answer and context. It does not
    # reopen, change or renew a document session.
    needs_retrieval = {r.question_id for r in retry_rows if not r.generated_answer}
    targets: _Targets = {}
    if needs_retrieval:
        questions = [q for q in run.dataset.questions if q.id in needs_retrieval]
        if len(questions) != len(needs_retrieval):
            raise EvaluationValidationError("A benchmark question is no longer available.")
        saved_doc = run.document_id if session_id in (None, run.session_id) else None
        targets = _prepare_targets(
            db, run.dataset, questions, session_id or run.session_id, document_id or saved_doc,
        )
        if session_id or document_id:
            run.session_id, run.document_id = _single_target(targets)

    run.status = EvaluationRunStatus.RUNNING
    run.error_message = None
    run.completed_at = None
    return _dispatch(db, run, retry_rows, targets, stop_on_rate_limit, schedule)


# ---------------------------------------------------------------------------
# Querying, Comparison, Overview & Export
# ---------------------------------------------------------------------------


def list_runs(
    db: DbSession, *, dataset_id: uuid.UUID | None = None
) -> list[EvaluationRun]:
    stmt = select(EvaluationRun).order_by(EvaluationRun.created_at.desc())
    if dataset_id is not None:
        stmt = stmt.where(EvaluationRun.dataset_id == dataset_id)
    return list(db.scalars(stmt).all())


def get_run(db: DbSession, run_id: uuid.UUID) -> EvaluationRun:
    run = db.get(EvaluationRun, run_id)
    if run is None:
        raise EvaluationNotFoundError(f"Evaluation run {run_id} not found")
    _recover_interrupted(db, run)
    return run


def get_overview(db: DbSession) -> dict[str, Any]:
    total_datasets = db.scalar(select(func.count()).select_from(EvaluationDataset)) or 0
    total_runs = db.scalar(select(func.count()).select_from(EvaluationRun)) or 0
    total_evaluated = db.scalar(select(func.count()).select_from(EvaluationResult)) or 0
    succeeded = (
        db.scalar(
            select(func.count())
            .select_from(EvaluationResult)
            .where(
                EvaluationResult.status.in_(
                    [EvaluationResultStatus.COMPLETED, EvaluationResultStatus.PARTIAL]
                )
            )
        )
        or 0
    )
    failed = (
        db.scalar(
            select(func.count())
            .select_from(EvaluationResult)
            .where(EvaluationResult.status == EvaluationResultStatus.FAILED)
        )
        or 0
    )
    skipped = (
        db.scalar(
            select(func.count())
            .select_from(EvaluationResult)
            .where(EvaluationResult.status == EvaluationResultStatus.SKIPPED)
        )
        or 0
    )
    pending = (
        db.scalar(
            select(func.count())
            .select_from(EvaluationResult)
            .where(EvaluationResult.status == EvaluationResultStatus.PENDING)
        )
        or 0
    )
    latest_run = db.scalars(
        select(EvaluationRun).order_by(EvaluationRun.created_at.desc()).limit(1)
    ).first()
    return {
        "total_datasets": int(total_datasets),
        "total_runs": int(total_runs),
        "total_questions_evaluated": int(succeeded + failed),
        "succeeded_evaluations": int(succeeded),
        "failed_evaluations": int(failed),
        "skipped_evaluations": int(skipped),
        "pending_evaluations": int(pending),
        "latest_run": latest_run,
    }


def compare_runs(
    db: DbSession, baseline_run_id: uuid.UUID, candidate_run_id: uuid.UUID
) -> dict[str, Any]:
    baseline = get_run(db, baseline_run_id)
    candidate = get_run(db, candidate_run_id)

    b_map = {r.question_id: r for r in baseline.results}
    c_map = {r.question_id: r for r in candidate.results}
    all_qids = list(dict.fromkeys([*b_map.keys(), *c_map.keys()]))

    per_question: list[dict[str, Any]] = []
    for qid in all_qids:
        b = b_map.get(qid)
        c = c_map.get(qid)
        per_question.append(
            {
                "question_id": qid,
                "question": (c.question if c else b.question),  # type: ignore[union-attr]
                "baseline_status": b.status.value if b else None,
                "candidate_status": c.status.value if c else None,
                "context_precision_delta": _delta(
                    c.context_precision if c else None, b.context_precision if b else None
                ),
                "context_recall_delta": _delta(
                    c.context_recall if c else None, b.context_recall if b else None
                ),
                "faithfulness_delta": _delta(
                    c.faithfulness if c else None, b.faithfulness if b else None
                ),
                "answer_relevancy_delta": _delta(
                    c.answer_relevancy if c else None, b.answer_relevancy if b else None
                ),
            }
        )

    return {
        "baseline_run": baseline,
        "candidate_run": candidate,
        "metric_deltas": {
            "context_precision": _delta(
                candidate.avg_context_precision, baseline.avg_context_precision
            ),
            "context_recall": _delta(
                candidate.avg_context_recall, baseline.avg_context_recall
            ),
            "faithfulness": _delta(
                candidate.avg_faithfulness, baseline.avg_faithfulness
            ),
            "answer_relevancy": _delta(
                candidate.avg_answer_relevancy, baseline.avg_answer_relevancy
            ),
        },
        "per_question": per_question,
    }


def build_report_dict(db: DbSession, run_id: uuid.UUID) -> dict[str, Any]:
    """Assemble a full exportable evaluation report without collapsing metrics."""
    run = get_run(db, run_id)
    dataset = run.dataset
    results = list(run.results)
    failed_cases = [
        {
            "question_id": str(r.question_id),
            "question": r.question,
            "status": r.status.value,
            "error_message": r.error_message,
            "metric_errors": r.metric_errors,
        }
        for r in results
        if r.status in (EvaluationResultStatus.FAILED, EvaluationResultStatus.SKIPPED)
        or r.metric_errors
    ]
    return {
        "report_type": "regenrag_ragas_evaluation_report",
        "run_id": str(run.id),
        "dataset": {
            "id": str(dataset.id),
            "name": dataset.name,
            "description": dataset.description,
            "document_id": str(dataset.document_id) if dataset.document_id else None,
            "session_id": str(dataset.session_id) if dataset.session_id else None,
        },
        "evaluation_date": (run.completed_at or run.created_at).isoformat(),
        "status": run.status.value,
        "provider_config": {
            "provider": run.provider,
            "model": run.model,
            "embedding_model": run.embedding_model,
            "rag_config": run.rag_config,
        },
        "counts": compute_run_counters(run),
        "average_metrics": {
            "context_precision": run.avg_context_precision,
            "context_recall": run.avg_context_recall,
            "faithfulness": run.avg_faithfulness,
            "answer_relevancy": run.avg_answer_relevancy,
        },
        "run_error": run.error_message,
        "per_question_results": [
            {
                "question_id": str(r.question_id),
                "category": r.category,
                "question": r.question,
                "reference_answer": r.reference_answer,
                "generated_answer": r.generated_answer,
                "context_precision": r.context_precision,
                "context_recall": r.context_recall,
                "faithfulness": r.faithfulness,
                "answer_relevancy": r.answer_relevancy,
                "rag_grounding_score": r.rag_grounding_score,
                "rag_answer_quality_score": r.rag_answer_quality_score,
                "rag_retrieval_decision": r.rag_retrieval_decision,
                "citations": r.citations,
                "status": r.status.value,
                "metric_errors": r.metric_errors,
                "error_message": r.error_message,
                "duration_ms": r.duration_ms,
            }
            for r in results
        ],
        "failed_or_partial_cases": failed_cases,
    }


def build_report_csv(db: DbSession, run_id: uuid.UUID) -> str:
    report = build_report_dict(db, run_id)
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow(
        [
            "question_id",
            "category",
            "status",
            "question",
            "reference_answer",
            "generated_answer",
            "context_precision",
            "context_recall",
            "faithfulness",
            "answer_relevancy",
            "rag_grounding_score",
            "rag_answer_quality_score",
            "error_message",
        ]
    )
    for row in report["per_question_results"]:
        writer.writerow(
            [
                row["question_id"],
                row["category"] or "",
                row["status"],
                row["question"],
                row["reference_answer"] or "",
                row["generated_answer"] or "",
                "" if row["context_precision"] is None else row["context_precision"],
                "" if row["context_recall"] is None else row["context_recall"],
                "" if row["faithfulness"] is None else row["faithfulness"],
                "" if row["answer_relevancy"] is None else row["answer_relevancy"],
                "" if row["rag_grounding_score"] is None else row["rag_grounding_score"],
                "" if row["rag_answer_quality_score"] is None else row["rag_answer_quality_score"],
                row["error_message"] or "",
            ]
        )
    return buf.getvalue()
