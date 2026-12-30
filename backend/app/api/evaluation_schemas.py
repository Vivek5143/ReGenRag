"""Pydantic schemas for the isolated RAGAS evaluation API."""

from __future__ import annotations

import uuid
from datetime import datetime
from typing import Any

from pydantic import BaseModel, Field, field_validator

from app.db.enums import (
    DatasetGenerationStatus,
    EvaluationCategory,
    EvaluationResultStatus,
    EvaluationRunStatus,
    QuestionGenerationStatus,
    QuestionReviewStatus,
)


class EvaluationDatasetCreate(BaseModel):
    name: str = Field(..., min_length=1, max_length=200)
    description: str | None = None
    document_id: uuid.UUID | None = None
    session_id: uuid.UUID | None = None

    @field_validator("name")
    @classmethod
    def _strip_name(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("name must not be blank")
        return s


class EvaluationDatasetUpdate(BaseModel):
    name: str | None = Field(default=None, min_length=1, max_length=200)
    description: str | None = None
    document_id: uuid.UUID | None = None
    session_id: uuid.UUID | None = None


class EvaluationQuestionCreate(BaseModel):
    question: str = Field(..., min_length=1)
    reference_answer: str | None = None
    reference_contexts: list[str] | None = None
    document_id: uuid.UUID | None = None
    session_id: uuid.UUID | None = None
    source_pages: list[int] | None = None
    expected_key_facts: list[str] | None = None
    category: EvaluationCategory = EvaluationCategory.FACTUAL_EXTRACTION
    difficulty: str | None = Field(default=None, max_length=20)
    metadata: dict[str, Any] | None = None

    @field_validator("question")
    @classmethod
    def _strip_question(cls, v: str) -> str:
        s = v.strip()
        if not s:
            raise ValueError("question must not be blank")
        return s

    @field_validator("source_pages")
    @classmethod
    def _positive_pages(cls, v: list[int] | None) -> list[int] | None:
        if v is None:
            return None
        for p in v:
            if p < 1:
                raise ValueError("source_pages must be positive 1-indexed integers")
        return v


class EvaluationQuestionUpdate(BaseModel):
    question: str | None = Field(default=None, min_length=1)
    reference_answer: str | None = None
    reference_contexts: list[str] | None = None
    document_id: uuid.UUID | None = None
    session_id: uuid.UUID | None = None
    source_pages: list[int] | None = None
    expected_key_facts: list[str] | None = None
    category: EvaluationCategory | None = None
    difficulty: str | None = Field(default=None, max_length=20)
    metadata: dict[str, Any] | None = None


class EvaluationQuestionResponse(BaseModel):
    id: uuid.UUID
    dataset_id: uuid.UUID
    question: str
    reference_answer: str | None
    reference_contexts: list[str] | None
    document_id: uuid.UUID | None
    session_id: uuid.UUID | None
    source_pages: list[int] | None
    expected_key_facts: list[str] | None
    category: EvaluationCategory
    difficulty: str | None
    supporting_evidence: list[dict[str, Any]] | None = None
    is_ai_generated: bool = False
    generation_status: QuestionGenerationStatus = QuestionGenerationStatus.MANUAL
    review_status: QuestionReviewStatus = QuestionReviewStatus.APPROVED
    reviewer_notes: str | None = None
    metadata: dict[str, Any] | None
    created_at: datetime
    updated_at: datetime


class EvaluationReviewSummary(BaseModel):
    total: int = 0
    pending_review: int = 0
    approved: int = 0
    rejected: int = 0
    needs_correction: int = 0


class EvaluationDatasetResponse(BaseModel):
    id: uuid.UUID
    name: str
    description: str | None
    document_id: uuid.UUID | None
    session_id: uuid.UUID | None
    source_filename: str | None = None
    generation_status: DatasetGenerationStatus = DatasetGenerationStatus.NONE
    generation_config: dict[str, Any] | None = None
    generation_stats: dict[str, Any] | None = None
    generation_error: str | None = None
    review_summary: EvaluationReviewSummary = Field(default_factory=EvaluationReviewSummary)
    question_count: int = 0
    run_count: int = 0
    created_at: datetime
    updated_at: datetime


class EvaluationDatasetDetailResponse(EvaluationDatasetResponse):
    questions: list[EvaluationQuestionResponse] = []


class AvailableDocumentResponse(BaseModel):
    document_id: uuid.UUID
    session_id: uuid.UUID
    filename: str
    status: str
    file_size: int
    chunk_count: int
    created_at: datetime
    processed_at: datetime | None


class QaPdfImportSummary(BaseModel):
    filename: str
    page_count: int
    total_extracted: int
    complete_pairs: int
    flagged_entries: int
    warnings: list[str] = []


class QaPdfImportResponse(EvaluationDatasetDetailResponse):
    import_summary: QaPdfImportSummary


class QuestionReviewRequest(BaseModel):
    review_status: QuestionReviewStatus
    question: str | None = Field(default=None, min_length=1)
    reference_answer: str | None = None
    expected_key_facts: list[str] | None = None
    source_pages: list[int] | None = None
    category: EvaluationCategory | None = None
    difficulty: str | None = Field(default=None, max_length=20)
    reviewer_notes: str | None = None


class BulkReviewRequest(BaseModel):
    question_ids: list[uuid.UUID] = Field(..., min_length=1)
    review_status: QuestionReviewStatus
    reviewer_notes: str | None = None


class EvaluationRunCreate(BaseModel):
    dataset_id: uuid.UUID
    session_id: uuid.UUID | None = None
    document_id: uuid.UUID | None = None
    question_ids: list[uuid.UUID] | None = None
    approved_only: bool = True
    stop_on_rate_limit: bool = True


class EvaluationMetricsSummary(BaseModel):
    context_precision: float | None = None
    context_recall: float | None = None
    faithfulness: float | None = None
    answer_relevancy: float | None = None


class EvaluationResultResponse(BaseModel):
    id: uuid.UUID
    run_id: uuid.UUID
    question_id: uuid.UUID
    question: str
    reference_answer: str | None
    category: str | None
    generated_answer: str | None
    retrieved_contexts: list[dict[str, Any]] | None
    citations: list[dict[str, Any]] | None
    context_precision: float | None
    context_recall: float | None
    faithfulness: float | None
    answer_relevancy: float | None
    rag_grounding_score: float | None
    rag_answer_quality_score: float | None
    rag_retrieval_decision: str | None
    rag_attempts: int | None
    status: EvaluationResultStatus
    metric_errors: dict[str, str] | None
    error_message: str | None
    duration_ms: float | None
    created_at: datetime


class EvaluationRunResumeRequest(BaseModel):
    document_id: uuid.UUID | None = None
    question_ids: list[uuid.UUID] | None = Field(default=None, min_length=1)
    stop_on_rate_limit: bool = True
    session_id: uuid.UUID | None = None


class EvaluationRunResponse(BaseModel):
    id: uuid.UUID
    dataset_id: uuid.UUID
    dataset_name: str | None = None
    session_id: uuid.UUID | None
    document_id: uuid.UUID | None
    status: EvaluationRunStatus
    provider: str
    model: str
    embedding_model: str
    rag_config: dict[str, Any] | None
    total_questions: int
    completed_questions: int
    processed_questions: int = 0
    succeeded_questions: int
    failed_questions: int
    skipped_questions: int = 0
    pending_questions: int = 0
    rate_limited: bool = False
    can_resume: bool = False
    metrics: EvaluationMetricsSummary
    error_message: str | None
    started_at: datetime | None
    completed_at: datetime | None
    created_at: datetime


class EvaluationRunDetailResponse(EvaluationRunResponse):
    results: list[EvaluationResultResponse] = []


class EvaluationOverviewResponse(BaseModel):
    total_datasets: int
    total_runs: int
    total_questions_evaluated: int
    succeeded_evaluations: int
    failed_evaluations: int
    skipped_evaluations: int = 0
    pending_evaluations: int = 0
    latest_run: EvaluationRunResponse | None = None
    latest_metrics: EvaluationMetricsSummary


class EvaluationQuestionDelta(BaseModel):
    question_id: uuid.UUID
    question: str
    baseline_status: str | None
    candidate_status: str | None
    context_precision_delta: float | None = None
    context_recall_delta: float | None = None
    faithfulness_delta: float | None = None
    answer_relevancy_delta: float | None = None


class EvaluationRunComparisonResponse(BaseModel):
    baseline_run: EvaluationRunResponse
    candidate_run: EvaluationRunResponse
    metric_deltas: EvaluationMetricsSummary
    per_question: list[EvaluationQuestionDelta]
