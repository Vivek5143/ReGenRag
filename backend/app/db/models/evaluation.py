"""ORM models for persistent RAGAS evaluation datasets, runs, and results.

Kept intentionally isolated from ephemeral ``sessions`` / ``documents`` /
``document_chunks`` cascades (``session_id`` and ``document_id`` are nullable
references with no destructive cascade) so evaluation history survives session
expiry, cleanup sweeps, and application restarts.
"""

from __future__ import annotations

import uuid
from datetime import datetime

import sqlalchemy as sa
from sqlalchemy import Boolean, DateTime, Float, ForeignKey, Integer, String, Text, Uuid
from sqlalchemy.dialects.postgresql import JSONB
from sqlalchemy.orm import Mapped, mapped_column, relationship

from app.db.database import Base
from app.db.enums import (
    DatasetGenerationStatus,
    EvaluationCategory,
    EvaluationResultStatus,
    EvaluationRunStatus,
    QuestionGenerationStatus,
    QuestionReviewStatus,
)
from app.db.models.session import utcnow


class EvaluationDataset(Base):
    """A named collection of evaluation questions for RAGAS benchmarking."""

    __tablename__ = "evaluation_datasets"
    owner_id: Mapped[str | None] = mapped_column(String(64), index=True)

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    name: Mapped[str] = mapped_column(String(200), nullable=False)
    description: Mapped[str | None] = mapped_column(Text, nullable=True)
    document_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True, index=True)
    session_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True, index=True)
    source_filename: Mapped[str | None] = mapped_column(String(255), nullable=True)
    generation_status: Mapped[DatasetGenerationStatus] = mapped_column(
        sa.Enum(DatasetGenerationStatus, name="dataset_generation_status"),
        default=DatasetGenerationStatus.NONE,
        server_default=DatasetGenerationStatus.NONE.value,
        nullable=False,
    )
    generation_config: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    generation_stats: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    generation_error: Mapped[str | None] = mapped_column(Text, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=sa.func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        onupdate=utcnow,
        server_default=sa.func.now(),
    )

    questions: Mapped[list["EvaluationQuestion"]] = relationship(
        back_populates="dataset",
        cascade="all, delete-orphan",
        order_by="EvaluationQuestion.created_at",
    )
    runs: Mapped[list["EvaluationRun"]] = relationship(
        back_populates="dataset",
        cascade="all, delete-orphan",
        order_by="EvaluationRun.created_at.desc()",
    )


class EvaluationQuestion(Base):
    """One question + optional ground-truth reference inside a dataset."""

    __tablename__ = "evaluation_questions"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    dataset_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("evaluation_datasets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    question: Mapped[str] = mapped_column(Text, nullable=False)
    reference_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    reference_contexts: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    document_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    session_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    source_pages: Mapped[list[int] | None] = mapped_column(JSONB, nullable=True)
    expected_key_facts: Mapped[list[str] | None] = mapped_column(JSONB, nullable=True)
    category: Mapped[EvaluationCategory] = mapped_column(
        sa.Enum(EvaluationCategory, name="evaluation_category"),
        default=EvaluationCategory.FACTUAL_EXTRACTION,
        server_default=EvaluationCategory.FACTUAL_EXTRACTION.value,
        nullable=False,
    )
    difficulty: Mapped[str | None] = mapped_column(String(20), nullable=True)
    supporting_evidence: Mapped[list[dict] | None] = mapped_column(JSONB, nullable=True)
    is_ai_generated: Mapped[bool] = mapped_column(
        Boolean, default=False, server_default=sa.text("false"), nullable=False
    )
    generation_status: Mapped[QuestionGenerationStatus] = mapped_column(
        sa.Enum(QuestionGenerationStatus, name="question_generation_status"),
        default=QuestionGenerationStatus.MANUAL,
        server_default=QuestionGenerationStatus.MANUAL.value,
        nullable=False,
    )
    review_status: Mapped[QuestionReviewStatus] = mapped_column(
        sa.Enum(QuestionReviewStatus, name="question_review_status"),
        default=QuestionReviewStatus.APPROVED,
        server_default=QuestionReviewStatus.APPROVED.value,
        nullable=False,
    )
    reviewer_notes: Mapped[str | None] = mapped_column(Text, nullable=True)
    meta: Mapped[dict | None] = mapped_column("metadata", JSONB, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=sa.func.now()
    )
    updated_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True),
        default=utcnow,
        onupdate=utcnow,
        server_default=sa.func.now(),
    )

    dataset: Mapped["EvaluationDataset"] = relationship(back_populates="questions")


class EvaluationRun(Base):
    """One on-demand execution of a dataset through ReGenRAG + RAGAS."""

    __tablename__ = "evaluation_runs"
    background_job: Mapped[bool] = mapped_column(Boolean, default=False, server_default=sa.false())

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    dataset_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("evaluation_datasets.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    session_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True, index=True)
    document_id: Mapped[uuid.UUID | None] = mapped_column(Uuid, nullable=True)
    status: Mapped[EvaluationRunStatus] = mapped_column(
        sa.Enum(EvaluationRunStatus, name="evaluation_run_status"),
        default=EvaluationRunStatus.PENDING,
        server_default=EvaluationRunStatus.PENDING.value,
        nullable=False,
    )
    provider: Mapped[str] = mapped_column(String(50), default="")
    model: Mapped[str] = mapped_column(String(120), default="")
    embedding_model: Mapped[str] = mapped_column(String(200), default="")
    rag_config: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    total_questions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    completed_questions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    succeeded_questions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    failed_questions: Mapped[int] = mapped_column(Integer, default=0, nullable=False)
    # Individual RAGAS metric averages (never replaced by a single composite score).
    avg_context_precision: Mapped[float | None] = mapped_column(Float, nullable=True)
    avg_context_recall: Mapped[float | None] = mapped_column(Float, nullable=True)
    avg_faithfulness: Mapped[float | None] = mapped_column(Float, nullable=True)
    avg_answer_relevancy: Mapped[float | None] = mapped_column(Float, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    started_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    completed_at: Mapped[datetime | None] = mapped_column(DateTime(timezone=True), nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=sa.func.now()
    )

    dataset: Mapped["EvaluationDataset"] = relationship(back_populates="runs")
    results: Mapped[list["EvaluationResult"]] = relationship(
        back_populates="run",
        cascade="all, delete-orphan",
        order_by="EvaluationResult.created_at",
    )


class EvaluationResult(Base):
    """Per-question snapshot + individual RAGAS metrics for an evaluation run."""

    __tablename__ = "evaluation_results"

    id: Mapped[uuid.UUID] = mapped_column(Uuid, primary_key=True, default=uuid.uuid4)
    run_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("evaluation_runs.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    question_id: Mapped[uuid.UUID] = mapped_column(
        ForeignKey("evaluation_questions.id", ondelete="CASCADE"),
        index=True,
        nullable=False,
    )
    # Snapshots preserve exact inputs even if the question is later edited.
    question: Mapped[str] = mapped_column(Text, nullable=False)
    reference_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    category: Mapped[str | None] = mapped_column(String(40), nullable=True)
    generated_answer: Mapped[str | None] = mapped_column(Text, nullable=True)
    retrieved_contexts: Mapped[list[dict] | None] = mapped_column(JSONB, nullable=True)
    citations: Mapped[list[dict] | None] = mapped_column(JSONB, nullable=True)
    # Four independent RAGAS metrics (NULL when unavailable/failed; never fabricated).
    context_precision: Mapped[float | None] = mapped_column(Float, nullable=True)
    context_recall: Mapped[float | None] = mapped_column(Float, nullable=True)
    faithfulness: Mapped[float | None] = mapped_column(Float, nullable=True)
    answer_relevancy: Mapped[float | None] = mapped_column(Float, nullable=True)
    # Runtime pipeline diagnostics captured alongside RAGAS for inspection.
    rag_grounding_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    rag_answer_quality_score: Mapped[float | None] = mapped_column(Float, nullable=True)
    rag_retrieval_decision: Mapped[str | None] = mapped_column(String(40), nullable=True)
    rag_attempts: Mapped[int | None] = mapped_column(Integer, nullable=True)
    status: Mapped[EvaluationResultStatus] = mapped_column(
        sa.Enum(EvaluationResultStatus, name="evaluation_result_status"),
        default=EvaluationResultStatus.PENDING,
        server_default=EvaluationResultStatus.PENDING.value,
        nullable=False,
    )
    metric_errors: Mapped[dict | None] = mapped_column(JSONB, nullable=True)
    error_message: Mapped[str | None] = mapped_column(Text, nullable=True)
    duration_ms: Mapped[float | None] = mapped_column(Float, nullable=True)
    created_at: Mapped[datetime] = mapped_column(
        DateTime(timezone=True), default=utcnow, server_default=sa.func.now()
    )

    run: Mapped["EvaluationRun"] = relationship(back_populates="results")
