"""Application settings, loaded from environment variables.

All configuration is environment-driven. No secrets or provider-specific
credentials are hardcoded here. Values are read from a ``.env`` file at the
backend root (or the process environment) via pydantic-settings.
"""

import json
from functools import lru_cache
from pathlib import Path
from typing import Annotated

from pydantic import AliasChoices, Field, field_validator, model_validator
from pydantic_settings import BaseSettings, NoDecode, SettingsConfigDict

# Paths in this file are resolved relative to the repository root. This module
# lives at <root>/backend/app/core/config.py, so:
#   parents[0] = app/core, parents[1] = app, parents[2] = backend,
#   parents[3] = repository root.
_BACKEND_DIR = Path(__file__).resolve().parents[2]
_PROJECT_ROOT = _BACKEND_DIR.parent

GROQ_GPT_OSS_20B = "openai/gpt-oss-20b"
GROQ_GPT_OSS_120B = "openai/gpt-oss-120b"


class Settings(BaseSettings):
    """Typed application settings with sane defaults for development."""

    model_config = SettingsConfigDict(
        env_file=str(_BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        # Ignore empty values so defaults apply when .env leaves a key blank.
        env_ignore_empty=True,
        hide_input_in_errors=True,
    )

    # --- Application -------------------------------------------------------
    app_name: str = "ReGenRAG"
    app_env: str = "development"
    app_users: str = Field(default="", repr=False)
    email_accounts_enabled: bool = False
    smtp_host: str = ""
    smtp_port: int = Field(default=587, ge=1, le=65535)
    smtp_username: str = Field(default="", repr=False)
    smtp_password: str = Field(default="", repr=False)
    smtp_from: str = ""
    smtp_max_concurrency: int = Field(default=3, ge=1, le=10)
    smtp_requests_per_minute: int = Field(default=30, ge=1)

    @property
    def auth_required(self) -> bool:
        return bool(self.app_users) or self.email_accounts_enabled

    # --- Database ----------------------------------------------------------
    # PostgreSQL + pgvector URL, e.g.
    # postgresql+psycopg2://user:pass@localhost:5432/regenrag
    database_url: str = Field(default="", repr=False)
    # Optional direct (non-pooled) PostgreSQL URL for Alembic migrations when
    # DATABASE_URL differs from the migration URL. Falls back to DATABASE_URL.
    database_url_unpooled: str = Field(default="", repr=False)
    # Optional isolated database used by the test suite. If left empty, tests
    # derive one from DATABASE_URL (e.g. "regenrag" -> "regenrag_test").
    test_database_url: str = Field(default="", repr=False)

    @property
    def direct_database_url(self) -> str:
        """Direct connection URL for migrations, defaulting to DATABASE_URL."""
        return self.database_url_unpooled or self.database_url

    # --- LLM provider (configurable, never hardcoded credentials) ----------
    llm_provider: str = "groq"
    llm_fallback_provider: str = ""
    llm_model: str = ""
    llm_api_key: str = Field(default="", repr=False)
    groq_api_key: str = Field(default="", repr=False)
    groq_relevance_model: str = GROQ_GPT_OSS_20B
    groq_rewriting_model: str = GROQ_GPT_OSS_20B
    groq_generation_model: str = GROQ_GPT_OSS_120B
    groq_verification_model: str = GROQ_GPT_OSS_20B
    groq_ragas_model: str = GROQ_GPT_OSS_120B
    gemini_api_key: str = Field(default="", repr=False)
    gemini_model: str = ""
    # One shared queue per provider across chat, evaluation and retries.
    # Accept old evaluation pacing names when the new names are absent.
    llm_max_concurrency: int = Field(default=1, ge=1)
    llm_request_delay_seconds: float = Field(
        default=5.0, ge=0, allow_inf_nan=False,
        validation_alias=AliasChoices("llm_request_delay_seconds", "ragas_min_request_interval_seconds"),
    )
    llm_max_retries: int = Field(
        default=5, ge=0, le=5,
        validation_alias=AliasChoices("llm_max_retries", "ragas_rate_limit_max_retries"),
    )
    llm_retry_base_delay_seconds: float = Field(
        default=5.0, ge=0, allow_inf_nan=False,
        validation_alias=AliasChoices("llm_retry_base_delay_seconds", "ragas_retry_base_delay_seconds"),
    )
    llm_retry_max_delay_seconds: float = Field(
        default=60.0, gt=0, allow_inf_nan=False,
        validation_alias=AliasChoices("llm_retry_max_delay_seconds", "ragas_retry_max_delay_seconds"),
    )
    # Optional primary endpoint override. Fallback always uses Google's URL.
    llm_base_url: str = ""
    # Cap on tokens in a generated answer.
    llm_max_tokens: int = 1024
    # Maximum wait between response reads for a single Gemini request.
    gemini_read_timeout_seconds: float = Field(default=90.0, gt=0, allow_inf_nan=False)

    # --- Embeddings ---------------------------------------------------------
    # Local FP32 ONNX embedding model directory (contains model.onnx and
    # tokenizer.json). Resolves to /data/models inside the backend Docker image.
    embedding_model_dir: Path = _PROJECT_ROOT / "data" / "models"
    # Logical model identifier (all-MiniLM-L6-v2 emits 384-dim vectors matching
    # the pgvector column EMBEDDING_DIMENSION).
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Embedding dimension for the pgvector column. Must match the actual output
    # dimension of EMBEDDING_MODEL; the embedder verifies this at load time and
    # refuses to run on a mismatch. Changing it requires a new migration.
    embedding_dimension: int = 384
    # Batch size used by the embedder. Default 2 keeps peak RAM low on
    # memory-constrained hosts (override via EMBEDDING_BATCH_SIZE).
    embedding_batch_size: int = Field(default=2, ge=1)

    # --- Chunking -----------------------------------------------------------
    # Character-based chunk window and overlap between consecutive chunks.
    # CHUNK_OVERLAP must be non-negative and strictly smaller than CHUNK_SIZE.
    chunk_size: int = 1000
    chunk_overlap: int = 200

    # --- Storage ------------------------------------------------------------
    upload_dir: Path = _PROJECT_ROOT / "data" / "uploads"
    processed_dir: Path = _PROJECT_ROOT / "data" / "processed"

    # --- RAG / session tuning ------------------------------------------------
    max_file_size_mb: int = 20
    session_ttl_minutes: int = 60
    session_cleanup_interval_seconds: int = Field(default=60, ge=0)
    max_retries: int = 3
    rag_top_k: int = 5
    # Upper bound on total chunks passed forward when supplemental
    # section-targeted retrieval augments semantic top-k hits.
    rag_max_combined_chunks: int = Field(default=12, ge=1, le=50)
    # Minimum cosine similarity for a retrieved chunk to count as relevant
    # evidence. Scores are cosine similarity (1 - cosine distance), so higher
    # is more relevant. Must be in [0, 1].
    retrieval_similarity_threshold: float = 0.65
    # Maximum self-healing retries for the RAG pipeline (Phase 6).
    # 0 = no retries (single attempt). 2 = initial + 2 retries = 3 total attempts.
    max_rag_retries: int = Field(default=2, ge=0)
    # Minimum grounding score [0, 1] for an answer to be considered grounded.
    # Phase 5 grounding evaluator produces scores in this range.
    grounding_threshold: float = Field(default=0.7, ge=0.0, le=1.0)

    # --- RAGAS Evaluation (isolated from runtime retrieval grading) ---------
    ragas_enabled: bool = True
    ragas_max_tokens: int = Field(default=1024, ge=128)
    ragas_timeout_seconds: float = Field(default=300.0, gt=0, allow_inf_nan=False)
    ragas_max_retries: int = Field(default=1, ge=0, le=5)
    # Number of synthetic questions generated per answer for Answer Relevancy.
    ragas_answer_relevancy_strictness: int = Field(default=1, ge=1, le=5)
    # Optional delay between evaluated questions to respect free-tier RPM caps.
    ragas_inter_question_delay_seconds: float = Field(default=0.0, ge=0.0, allow_inf_nan=False)

    # --- Observability & security --------------------------------------------
    metrics_enabled: bool = True
    # Optional Bearer token protecting /metrics. Empty allows unauthenticated
    # access (appropriate only on a private network or local development).
    metrics_token: str = Field(default="", repr=False)
    # Per-IP sliding-window rate limit (requests/min, 0 = disabled). Skips
    # /health and /ready probes. Set a positive limit in public deployments.
    rate_limit_requests_per_minute: int = Field(default=0, ge=0)

    # --- CORS settings -------------------------------------------------------
    # Explicit origins avoid invalid wildcard + allow_credentials combinations.
    # Override via BACKEND_CORS_ORIGINS (comma-separated or JSON array).
    backend_cors_origins: Annotated[list[str], NoDecode] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    @field_validator("backend_cors_origins", mode="before")
    @classmethod
    def _parse_cors_origins(cls, value: object) -> object:
        """Accept either a JSON array or a comma-separated string from env."""
        if isinstance(value, str):
            stripped = value.strip()
            if stripped.startswith("["):
                return json.loads(stripped)
            return [origin.strip() for origin in stripped.split(",") if origin.strip()]
        return value

    @property
    def max_upload_bytes(self) -> int:
        """Maximum upload size in bytes."""
        return self.max_file_size_mb * 1024 * 1024

    @model_validator(mode="after")
    def _resolve_relative_dirs(self) -> "Settings":
        """Resolve relative storage dirs against the repository root."""
        if not self.upload_dir.is_absolute():
            self.upload_dir = (_PROJECT_ROOT / self.upload_dir).resolve()
        if not self.processed_dir.is_absolute():
            self.processed_dir = (_PROJECT_ROOT / self.processed_dir).resolve()
        if not self.embedding_model_dir.is_absolute():
            self.embedding_model_dir = (_PROJECT_ROOT / self.embedding_model_dir).resolve()
        return self

    @model_validator(mode="after")
    def _validate_chunking(self) -> "Settings":
        """Guard against invalid chunk window combinations."""
        if self.chunk_size <= 0:
            raise ValueError("CHUNK_SIZE must be a positive integer")
        if not (0 <= self.chunk_overlap < self.chunk_size):
            raise ValueError(
                "CHUNK_OVERLAP must be >= 0 and strictly smaller than CHUNK_SIZE"
            )
        return self

    @model_validator(mode="after")
    def _validate_retrieval_threshold(self) -> "Settings":
        """Guard against an out-of-range similarity threshold."""
        if not (0.0 <= self.retrieval_similarity_threshold <= 1.0):
            raise ValueError(
                "RETRIEVAL_SIMILARITY_THRESHOLD must be between 0 and 1"
            )
        return self


@lru_cache
def get_settings() -> Settings:
    """Return a cached Settings instance.

    Cached so that a single process reads its configuration once and reuses
    it across request handlers.
    """
    return Settings()


settings = get_settings()
