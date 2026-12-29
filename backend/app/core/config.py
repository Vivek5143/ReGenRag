"""Application settings, loaded from environment variables.

All configuration is environment-driven. No secrets or provider-specific
credentials are hardcoded here. Values are read from a ``.env`` file at the
backend root (or the process environment) via pydantic-settings.
"""

from functools import lru_cache
from pathlib import Path

from pydantic import Field, model_validator
from pydantic_settings import BaseSettings, SettingsConfigDict

# Paths in this file are resolved relative to the repository root. This module
# lives at <root>/backend/app/core/config.py, so:
#   parents[0] = app/core, parents[1] = app, parents[2] = backend,
#   parents[3] = repository root.
_BACKEND_DIR = Path(__file__).resolve().parents[2]
_PROJECT_ROOT = _BACKEND_DIR.parent


class Settings(BaseSettings):
    """Typed application settings with sane defaults for development."""

    model_config = SettingsConfigDict(
        env_file=str(_BACKEND_DIR / ".env"),
        env_file_encoding="utf-8",
        case_sensitive=False,
        extra="ignore",
        # Ignore empty values so defaults apply when .env leaves a key blank.
        env_ignore_empty=True,
    )

    # --- Application -------------------------------------------------------
    app_name: str = "ReGenRAG"
    app_env: str = "development"

    # --- Database ----------------------------------------------------------
    # PostgreSQL + pgvector URL, e.g.
    # postgresql+psycopg2://user:pass@localhost:5432/regenrag
    database_url: str = ""
    # Optional isolated database used by the test suite. If left empty, tests
    # derive one from DATABASE_URL (e.g. "regenrag" -> "regenrag_test").
    test_database_url: str = ""

    # --- LLM provider (configurable, never hardcoded credentials) ----------
    llm_provider: str = ""
    llm_model: str = ""
    llm_api_key: str = ""
    # Base URL for OpenAI-compatible endpoints (``openai``/``ollama``). Leave
    # empty to use the provider's default (OpenAI) or localhost (Ollama).
    llm_base_url: str = ""
    # Cap on tokens in a generated answer.
    llm_max_tokens: int = 512
    # Maximum wait between response reads for a single Gemini request.
    gemini_read_timeout_seconds: float = Field(default=90.0, gt=0, allow_inf_nan=False)

    # --- Embeddings ---------------------------------------------------------
    # Local sentence-transformers model run on-device (no API key, no external
    # calls). all-MiniLM-L6-v2 emits 384-dim vectors, matching the pgvector
    # column (EMBEDDING_DIMENSION).
    embedding_model: str = "sentence-transformers/all-MiniLM-L6-v2"
    # Embedding dimension for the pgvector column. Must match the actual output
    # dimension of EMBEDDING_MODEL; the embedder verifies this at load time and
    # refuses to run on a mismatch. Changing it requires a new migration.
    embedding_dimension: int = 384
    # Batch size used by the embedder so many chunks are encoded in one call.
    embedding_batch_size: int = 32
    # Seed applied at model load so embeddings are deterministic for the same
    # input.
    embedding_seed: int = 42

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

    # --- CORS settings -------------------------------------------------------
    # Explicit origins avoid invalid wildcard + allow_credentials combinations.
    # Override via BACKEND_CORS_ORIGINS (comma-separated or JSON array).
    backend_cors_origins: list[str] = [
        "http://localhost:5173",
        "http://127.0.0.1:5173",
    ]

    @model_validator(mode="after")
    def _validate_cors_origins(self) -> "Settings":
        """Ensure CORS origins is a list."""
        if isinstance(self.backend_cors_origins, str):
            # Handle comma-separated string from environment
            origins = [origin.strip() for origin in self.backend_cors_origins.split(",")]
            self.backend_cors_origins = origins
        return self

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
