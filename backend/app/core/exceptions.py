"""Domain exceptions raised by services and mapped to HTTP statuses in routes."""


class ReGenRAGError(Exception):
    """Base class for application domain errors."""


class AccessError(ReGenRAGError):
    """A request was refused before accessing application data."""

    def __init__(self, status_code: int, message: str) -> None:
        super().__init__(message)
        self.status_code = status_code


class SessionNotFoundError(ReGenRAGError):
    """A requested session does not exist."""


class SessionNotActiveError(ReGenRAGError):
    """A session is not active (expired/closed) and cannot receive documents."""


class DocumentNotFoundError(ReGenRAGError):
    """A requested document does not exist."""


class DocumentValidationError(ReGenRAGError):
    """An upload failed validation (type, size, path)."""


class DocumentProcessingError(ReGenRAGError):
    """PDF parsing, chunking, embedding, or persistence failed during ingestion."""


class NoProcessedDocumentError(ReGenRAGError):
    """A session has no processed document to query against."""


class RetrievalError(ReGenRAGError):
    """Vector similarity retrieval failed (embedding, database, or search)."""


class LLMConfigError(ReGenRAGError):
    """No LLM provider is configured, or its configuration is invalid."""


class LLMError(ReGenRAGError):
    """An LLM provider call failed (network, HTTP, or malformed response)."""


class ProviderError(LLMError):
    """Sanitized provider failure carrying retry metadata outside the message."""

    def __init__(
        self, message: str, *, transient: bool, unavailable: bool = False,
        retry_after: float | None = None,
    ) -> None:
        super().__init__(message)
        self.transient = transient
        self.unavailable = unavailable
        self.retry_after = retry_after


class EvaluationNotFoundError(ReGenRAGError):
    """A requested evaluation dataset, question, or run does not exist."""


class EvaluationValidationError(ReGenRAGError):
    """An evaluation dataset, question, or run request failed validation."""
