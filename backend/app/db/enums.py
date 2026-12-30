"""Domain enums shared by models, services, and API schemas."""

import enum


class SessionStatus(str, enum.Enum):
    """Lifecycle status of a temporary document session."""

    ACTIVE = "ACTIVE"
    EXPIRED = "EXPIRED"
    CLOSED = "CLOSED"


class DocumentStatus(str, enum.Enum):
    """Lifecycle status of an uploaded document."""

    UPLOADED = "UPLOADED"
    PROCESSING = "PROCESSING"
    PROCESSED = "PROCESSED"
    FAILED = "FAILED"
    DELETED = "DELETED"


class EvaluationCategory(str, enum.Enum):
    """Question categories supported in RAGAS evaluation datasets."""

    FACTUAL_EXTRACTION = "FACTUAL_EXTRACTION"
    CONCEPTUAL = "CONCEPTUAL"
    TECHNICAL = "TECHNICAL"
    MULTI_SECTION = "MULTI_SECTION"
    NUMERICAL = "NUMERICAL"
    COMPARISON = "COMPARISON"
    COMPLETENESS = "COMPLETENESS"
    REASONING = "REASONING"
    UNANSWERABLE = "UNANSWERABLE"


class DatasetGenerationStatus(str, enum.Enum):
    """Lifecycle status of AI-assisted dataset generation for a dataset."""

    NONE = "NONE"
    GENERATING = "GENERATING"
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"


class QuestionGenerationStatus(str, enum.Enum):
    """How an evaluation question was produced."""

    MANUAL = "MANUAL"
    GENERATED = "GENERATED"
    FAILED = "FAILED"


class QuestionReviewStatus(str, enum.Enum):
    """Human review / approval state for an evaluation question."""

    PENDING_REVIEW = "PENDING_REVIEW"
    APPROVED = "APPROVED"
    REJECTED = "REJECTED"
    NEEDS_CORRECTION = "NEEDS_CORRECTION"


class EvaluationRunStatus(str, enum.Enum):
    """Lifecycle status of an on-demand RAGAS evaluation run."""

    PENDING = "PENDING"
    RUNNING = "RUNNING"
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"


class EvaluationResultStatus(str, enum.Enum):
    """Outcome status for one question inside an evaluation run."""

    PENDING = "PENDING"
    COMPLETED = "COMPLETED"
    PARTIAL = "PARTIAL"
    FAILED = "FAILED"
    SKIPPED = "SKIPPED"