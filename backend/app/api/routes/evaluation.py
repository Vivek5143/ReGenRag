"""FastAPI routes for the isolated RAGAS Evaluation Framework & Admin Dashboard.

All routes live under ``/api/v1/evaluation`` and never run automatically on
normal chatbot queries.
"""

from __future__ import annotations

import uuid

from fastapi import APIRouter, BackgroundTasks, Depends, File, Form, Query, Response, UploadFile, status
from sqlalchemy.orm import Session as DbSession

from app.api.evaluation_schemas import (
    AvailableDocumentResponse,
    BulkReviewRequest,
    EvaluationDatasetCreate,
    EvaluationDatasetDetailResponse,
    EvaluationDatasetResponse,
    EvaluationDatasetUpdate,
    EvaluationMetricsSummary,
    EvaluationOverviewResponse,
    EvaluationQuestionCreate,
    EvaluationQuestionResponse,
    EvaluationQuestionUpdate,
    EvaluationResultResponse,
    EvaluationReviewSummary,
    EvaluationRunComparisonResponse,
    EvaluationRunCreate,
    EvaluationRunDetailResponse,
    EvaluationRunResponse,
    EvaluationRunResumeRequest,
    QaPdfImportResponse,
    QaPdfImportSummary,
    QuestionReviewRequest,
)
from app.db.database import get_db
from app.db.enums import QuestionReviewStatus
from app.db.models.evaluation import (
    EvaluationDataset,
    EvaluationQuestion,
    EvaluationResult,
    EvaluationRun,
)
from app.services import (
    evaluation_service,
    qa_pdf_importer,
)

router = APIRouter(prefix="/evaluation", tags=["evaluation"])


def _question_dto(q: EvaluationQuestion) -> EvaluationQuestionResponse:
    return EvaluationQuestionResponse(
        id=q.id,
        dataset_id=q.dataset_id,
        question=q.question,
        reference_answer=q.reference_answer,
        reference_contexts=q.reference_contexts,
        document_id=q.document_id,
        session_id=q.session_id,
        source_pages=q.source_pages,
        expected_key_facts=q.expected_key_facts,
        category=q.category,
        difficulty=q.difficulty,
        supporting_evidence=q.supporting_evidence,
        is_ai_generated=q.is_ai_generated,
        generation_status=q.generation_status,
        review_status=q.review_status,
        reviewer_notes=q.reviewer_notes,
        metadata=q.meta,
        created_at=q.created_at,
        updated_at=q.updated_at,
    )


def _review_summary(questions: list[EvaluationQuestion]) -> EvaluationReviewSummary:
    counts = {
        QuestionReviewStatus.PENDING_REVIEW: 0,
        QuestionReviewStatus.APPROVED: 0,
        QuestionReviewStatus.REJECTED: 0,
        QuestionReviewStatus.NEEDS_CORRECTION: 0,
    }
    for q in questions:
        counts[q.review_status] = counts.get(q.review_status, 0) + 1
    return EvaluationReviewSummary(
        total=len(questions),
        pending_review=counts[QuestionReviewStatus.PENDING_REVIEW],
        approved=counts[QuestionReviewStatus.APPROVED],
        rejected=counts[QuestionReviewStatus.REJECTED],
        needs_correction=counts[QuestionReviewStatus.NEEDS_CORRECTION],
    )


def _dataset_dto(
    d: EvaluationDataset, question_count: int, run_count: int,
    questions: list[EvaluationQuestion] | None = None,
) -> EvaluationDatasetResponse:
    return EvaluationDatasetResponse(
        id=d.id,
        name=d.name,
        description=d.description,
        document_id=d.document_id,
        session_id=d.session_id,
        source_filename=d.source_filename,
        generation_status=d.generation_status,
        generation_config=d.generation_config,
        generation_stats=d.generation_stats,
        generation_error=d.generation_error,
        review_summary=_review_summary(questions if questions is not None else []),
        question_count=question_count,
        run_count=run_count,
        created_at=d.created_at,
        updated_at=d.updated_at,
    )


def _metrics_dto(run: EvaluationRun | None) -> EvaluationMetricsSummary:
    if run is None:
        return EvaluationMetricsSummary()
    return EvaluationMetricsSummary(
        context_precision=run.avg_context_precision,
        context_recall=run.avg_context_recall,
        faithfulness=run.avg_faithfulness,
        answer_relevancy=run.avg_answer_relevancy,
    )


def _run_dto(run: EvaluationRun) -> EvaluationRunResponse:
    c = evaluation_service.compute_run_counters(run)
    return EvaluationRunResponse(
        id=run.id,
        dataset_id=run.dataset_id,
        dataset_name=run.dataset.name if run.dataset is not None else None,
        session_id=run.session_id,
        document_id=run.document_id,
        status=run.status,
        provider=run.provider,
        model=run.model,
        embedding_model=run.embedding_model,
        rag_config=run.rag_config,
        total_questions=c["total_questions"],
        completed_questions=c["processed_questions"],
        processed_questions=c["processed_questions"],
        succeeded_questions=c["succeeded_questions"],
        failed_questions=c["failed_questions"],
        skipped_questions=c["skipped_questions"],
        pending_questions=c["pending_questions"],
        rate_limited=c["rate_limited"],
        can_resume=c["can_resume"],
        metrics=_metrics_dto(run),
        error_message=run.error_message,
        started_at=run.started_at,
        completed_at=run.completed_at,
        created_at=run.created_at,
    )


def _result_dto(r: EvaluationResult) -> EvaluationResultResponse:
    return EvaluationResultResponse(
        id=r.id,
        run_id=r.run_id,
        question_id=r.question_id,
        question=r.question,
        reference_answer=r.reference_answer,
        category=r.category,
        generated_answer=r.generated_answer,
        retrieved_contexts=r.retrieved_contexts,
        citations=r.citations,
        context_precision=r.context_precision,
        context_recall=r.context_recall,
        faithfulness=r.faithfulness,
        answer_relevancy=r.answer_relevancy,
        rag_grounding_score=r.rag_grounding_score,
        rag_answer_quality_score=r.rag_answer_quality_score,
        rag_retrieval_decision=r.rag_retrieval_decision,
        rag_attempts=r.rag_attempts,
        status=r.status,
        metric_errors=r.metric_errors,
        error_message=r.error_message,
        duration_ms=r.duration_ms,
        created_at=r.created_at,
    )


@router.get("/overview", response_model=EvaluationOverviewResponse)
def get_evaluation_overview(db: DbSession = Depends(get_db)):
    info = evaluation_service.get_overview(db)
    latest = info["latest_run"]
    return EvaluationOverviewResponse(
        total_datasets=info["total_datasets"],
        total_runs=info["total_runs"],
        total_questions_evaluated=info["total_questions_evaluated"],
        succeeded_evaluations=info["succeeded_evaluations"],
        failed_evaluations=info["failed_evaluations"],
        skipped_evaluations=info["skipped_evaluations"],
        pending_evaluations=info["pending_evaluations"],
        latest_run=_run_dto(latest) if latest is not None else None,
        latest_metrics=_metrics_dto(latest),
    )


# --- Source Documents & PDF Import ---


@router.get("/documents", response_model=list[AvailableDocumentResponse])
def list_available_documents(db: DbSession = Depends(get_db)):
    """List only indexed PDFs available to an evaluation right now."""
    return [
        AvailableDocumentResponse(
            document_id=d.id,
            session_id=d.session_id,
            filename=d.filename,
            status=d.status.value,
            file_size=d.file_size,
            chunk_count=count,
            created_at=d.created_at,
            processed_at=d.processed_at,
        )
        for d, count in evaluation_service.available_documents(db)
    ]


@router.post(
    "/datasets/import-qa-pdf",
    response_model=QaPdfImportResponse,
    status_code=status.HTTP_201_CREATED,
)
def import_qa_pdf(
    file: UploadFile = File(...),
    name: str | None = Form(default=None),
    description: str | None = Form(default=None),
    target_session_id: uuid.UUID | None = Form(default=None),
    target_document_id: uuid.UUID | None = Form(default=None),
    db: DbSession = Depends(get_db),
):
    """Deterministically extract user-provided Q&A pairs from a PDF (0 LLM calls)."""
    ds, summary = qa_pdf_importer.import_qa_pdf_dataset(
        db,
        file=file,
        name=name,
        description=description,
        target_session_id=target_session_id,
        target_document_id=target_document_id,
    )
    return QaPdfImportResponse(
        **_dataset_dto(ds, len(ds.questions), len(ds.runs), ds.questions).model_dump(),
        questions=[_question_dto(q) for q in ds.questions],
        import_summary=QaPdfImportSummary(**summary),
    )


# --- Datasets ---


@router.post(
    "/datasets",
    response_model=EvaluationDatasetResponse,
    status_code=status.HTTP_201_CREATED,
)
def create_dataset(payload: EvaluationDatasetCreate, db: DbSession = Depends(get_db)):
    ds = evaluation_service.create_dataset(
        db,
        name=payload.name,
        description=payload.description,
        document_id=payload.document_id,
        session_id=payload.session_id,
    )
    return _dataset_dto(ds, 0, 0)


@router.get("/datasets", response_model=list[EvaluationDatasetResponse])
def list_datasets(db: DbSession = Depends(get_db)):
    return [
        _dataset_dto(ds, q_count, r_count)
        for ds, q_count, r_count in evaluation_service.list_datasets(db)
    ]


@router.get("/datasets/{dataset_id}", response_model=EvaluationDatasetDetailResponse)
def get_dataset(dataset_id: uuid.UUID, db: DbSession = Depends(get_db)):
    ds = evaluation_service.get_dataset(db, dataset_id)
    return EvaluationDatasetDetailResponse(
        **_dataset_dto(ds, len(ds.questions), len(ds.runs), ds.questions).model_dump(),
        questions=[_question_dto(q) for q in ds.questions],
    )


@router.patch("/datasets/{dataset_id}", response_model=EvaluationDatasetResponse)
def update_dataset(
    dataset_id: uuid.UUID,
    payload: EvaluationDatasetUpdate,
    db: DbSession = Depends(get_db),
):
    ds = evaluation_service.update_dataset(
        db,
        dataset_id,
        name=payload.name,
        description=payload.description,
        document_id=payload.document_id,
        session_id=payload.session_id,
        fields_set=payload.model_fields_set,
    )
    return _dataset_dto(ds, len(ds.questions), len(ds.runs))


@router.delete("/datasets/{dataset_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_dataset(dataset_id: uuid.UUID, db: DbSession = Depends(get_db)):
    evaluation_service.delete_dataset(db, dataset_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --- Questions ---


@router.post(
    "/datasets/{dataset_id}/questions",
    response_model=EvaluationQuestionResponse,
    status_code=status.HTTP_201_CREATED,
)
def add_question(
    dataset_id: uuid.UUID,
    payload: EvaluationQuestionCreate,
    db: DbSession = Depends(get_db),
):
    q = evaluation_service.add_question(
        db,
        dataset_id,
        question=payload.question,
        reference_answer=payload.reference_answer,
        reference_contexts=payload.reference_contexts,
        document_id=payload.document_id,
        session_id=payload.session_id,
        source_pages=payload.source_pages,
        expected_key_facts=payload.expected_key_facts,
        category=payload.category,
        difficulty=payload.difficulty,
        metadata=payload.metadata,
    )
    return _question_dto(q)


@router.patch("/questions/{question_id}", response_model=EvaluationQuestionResponse)
def update_question(
    question_id: uuid.UUID,
    payload: EvaluationQuestionUpdate,
    db: DbSession = Depends(get_db),
):
    updates = payload.model_dump(exclude_unset=True)
    q = evaluation_service.update_question(db, question_id, updates)
    return _question_dto(q)


@router.post("/questions/{question_id}/review", response_model=EvaluationQuestionResponse)
def review_question(
    question_id: uuid.UUID,
    payload: QuestionReviewRequest,
    db: DbSession = Depends(get_db),
):
    edits = payload.model_dump(
        exclude_unset=True, exclude={"review_status", "reviewer_notes"}
    )
    q = evaluation_service.review_question(
        db,
        question_id,
        review_status=payload.review_status,
        edits=edits,
        reviewer_notes=payload.reviewer_notes,
    )
    return _question_dto(q)


@router.post("/datasets/{dataset_id}/questions/bulk-review")
def bulk_review_questions(
    dataset_id: uuid.UUID,
    payload: BulkReviewRequest,
    db: DbSession = Depends(get_db),
):
    updated = evaluation_service.bulk_review_questions(
        db,
        dataset_id,
        question_ids=payload.question_ids,
        review_status=payload.review_status,
        reviewer_notes=payload.reviewer_notes,
    )
    return {"updated": updated, "review_status": payload.review_status.value}


@router.delete("/questions/{question_id}", status_code=status.HTTP_204_NO_CONTENT)
def delete_question(question_id: uuid.UUID, db: DbSession = Depends(get_db)):
    evaluation_service.delete_question(db, question_id)
    return Response(status_code=status.HTTP_204_NO_CONTENT)


# --- Runs, Comparison & Export ---


@router.post(
    "/runs",
    response_model=EvaluationRunDetailResponse,
    status_code=status.HTTP_201_CREATED,
    responses={202: {"model": EvaluationRunDetailResponse}},
)
def start_evaluation_run(
    payload: EvaluationRunCreate, response: Response, tasks: BackgroundTasks,
    background: bool = False, db: DbSession = Depends(get_db),
):
    if background:
        response.status_code = 202
    run = evaluation_service.execute_evaluation_run(
        db,
        schedule=tasks.add_task if background else None,
        dataset_id=payload.dataset_id,
        session_id=payload.session_id,
        document_id=payload.document_id,
        question_ids=payload.question_ids,
        approved_only=payload.approved_only,
        stop_on_rate_limit=payload.stop_on_rate_limit,
    )
    return EvaluationRunDetailResponse(
        **_run_dto(run).model_dump(),
        results=[_result_dto(r) for r in run.results],
    )


@router.get("/runs", response_model=list[EvaluationRunResponse])
def list_evaluation_runs(
    dataset_id: uuid.UUID | None = Query(default=None),
    db: DbSession = Depends(get_db),
):
    return [_run_dto(r) for r in evaluation_service.list_runs(db, dataset_id=dataset_id)]


@router.get("/runs/compare", response_model=EvaluationRunComparisonResponse)
def compare_evaluation_runs(
    baseline_run_id: uuid.UUID = Query(...),
    candidate_run_id: uuid.UUID = Query(...),
    db: DbSession = Depends(get_db),
):
    comparison = evaluation_service.compare_runs(db, baseline_run_id, candidate_run_id)
    return EvaluationRunComparisonResponse(
        baseline_run=_run_dto(comparison["baseline_run"]),
        candidate_run=_run_dto(comparison["candidate_run"]),
        metric_deltas=EvaluationMetricsSummary(**comparison["metric_deltas"]),
        per_question=comparison["per_question"],
    )


@router.post(
    "/runs/{run_id}/resume",
    response_model=EvaluationRunDetailResponse,
    responses={202: {"model": EvaluationRunDetailResponse}},
)
def resume_evaluation_run(
    run_id: uuid.UUID,
    response: Response,
    tasks: BackgroundTasks,
    payload: EvaluationRunResumeRequest | None = None,
    background: bool = False,
    db: DbSession = Depends(get_db),
):
    """Resume all retryable questions or only the supplied question IDs."""
    if background:
        response.status_code = 202
    req = payload or EvaluationRunResumeRequest()
    run = evaluation_service.resume_evaluation_run(
        db,
        run_id,
        schedule=tasks.add_task if background else None,
        session_id=req.session_id,
        document_id=req.document_id,
        question_ids=req.question_ids,
        stop_on_rate_limit=req.stop_on_rate_limit,
    )
    return EvaluationRunDetailResponse(
        **_run_dto(run).model_dump(),
        results=[_result_dto(r) for r in run.results],
    )


@router.get("/runs/{run_id}", response_model=EvaluationRunDetailResponse)
def get_evaluation_run(run_id: uuid.UUID, db: DbSession = Depends(get_db)):
    run = evaluation_service.get_run(db, run_id)
    return EvaluationRunDetailResponse(
        **_run_dto(run).model_dump(),
        results=[_result_dto(r) for r in run.results],
    )


@router.get("/runs/{run_id}/export")
def export_evaluation_run(
    run_id: uuid.UUID,
    format: str = Query(default="json", pattern="^(json|csv)$"),
    db: DbSession = Depends(get_db),
):
    if format == "csv":
        csv_text = evaluation_service.build_report_csv(db, run_id)
        return Response(
            content=csv_text,
            media_type="text/csv; charset=utf-8",
            headers={
                "Content-Disposition": f'attachment; filename="ragas_report_{run_id}.csv"'
            },
        )
    return evaluation_service.build_report_dict(db, run_id)
