"""ReGenRAG FastAPI application entrypoint.

The application is assembled here and routers are mounted. Endpoints live in
their route modules; this file only wires them together.

Phase 3 wires in the baseline RAG query endpoint (retrieval + generation) on
top of the Phase 2 ingestion pipeline.
Phase 8 adds production API foundation: request ID middleware, global exception
handling, and standardized error responses.
Phase 8.2 adds observability: structured logging, metrics, health/readiness endpoints.
"""

import hmac
from contextlib import asynccontextmanager

import anyio
from fastapi import FastAPI, Request
from fastapi.exceptions import RequestValidationError
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import JSONResponse
from starlette.exceptions import HTTPException as StarletteHTTPException

from app.api.api_router import api_router
from app.api.routes import health
from app.api.routes.auth import router as auth_router
from app.core.auth import validate_deployment
from app.core.config import settings
from app.core.exceptions import (
    AccessError,
    SessionNotFoundError,
    SessionNotActiveError,
    DocumentNotFoundError,
    DocumentValidationError,
    DocumentProcessingError,
    NoProcessedDocumentError,
    RetrievalError,
    LLMConfigError,
    LLMError,
    EvaluationNotFoundError,
    EvaluationValidationError,
    ReGenRAGError,
)
from app.core.metrics import get_metrics
from app.services.cleanup_service import run_periodic_cleanup
from app.core.middleware import (
    access_error_handler,
    RequestIDMiddleware,
    create_error_response,
    document_not_found_handler,
    document_validation_handler,
    document_processing_handler,
    general_exception_handler,
    http_exception_handler,
    llm_config_error_handler,
    llm_error_handler,
    evaluation_not_found_handler,
    evaluation_validation_handler,
    no_processed_document_handler,
    regenrag_error_handler,
    retrieval_error_handler,
    request_validation_exception_handler,
    session_not_active_handler,
    session_not_found_handler,
)


@asynccontextmanager
async def lifespan(app: FastAPI):
    async with anyio.create_task_group() as tasks:
        if settings.session_cleanup_interval_seconds:
            tasks.start_soon(run_periodic_cleanup, settings.session_cleanup_interval_seconds)
        try:
            yield
        finally:
            tasks.cancel_scope.cancel()


def create_app() -> FastAPI:
    """Application factory used by uvicorn, tests, and ASGI servers."""
    validate_deployment()
    app = FastAPI(
        openapi_url=None if settings.app_env == "production" else "/openapi.json",
        lifespan=lifespan,
        title=settings.app_name,
        version="0.3.0",
        description="Self-healing RAG for evidence-grounded document intelligence.",
    )

    # Mail waits for independent capacity before taking a worker thread.
    app.state.mail_limiter = anyio.CapacityLimiter(settings.smtp_max_concurrency)

    # Add request ID middleware
    app.add_middleware(RequestIDMiddleware)

    # Add CORS middleware
    app.add_middleware(
        CORSMiddleware,
        allow_origins=settings.backend_cors_origins,
        allow_credentials=True,
        allow_methods=["GET", "POST", "PUT", "PATCH", "DELETE", "OPTIONS"],
        allow_headers=["Content-Type", "Authorization", "X-Request-ID", "X-ReGenRAG"],
        expose_headers=["X-Request-ID"],
    )

    # Add exception handlers for standardized error responses
    app.add_exception_handler(AccessError, access_error_handler)
    app.add_exception_handler(SessionNotFoundError, session_not_found_handler)
    app.add_exception_handler(SessionNotActiveError, session_not_active_handler)
    app.add_exception_handler(DocumentNotFoundError, document_not_found_handler)
    app.add_exception_handler(DocumentValidationError, document_validation_handler)
    app.add_exception_handler(DocumentProcessingError, document_processing_handler)
    app.add_exception_handler(NoProcessedDocumentError, no_processed_document_handler)
    app.add_exception_handler(RetrievalError, retrieval_error_handler)
    app.add_exception_handler(LLMConfigError, llm_config_error_handler)
    app.add_exception_handler(LLMError, llm_error_handler)
    app.add_exception_handler(EvaluationNotFoundError, evaluation_not_found_handler)
    app.add_exception_handler(EvaluationValidationError, evaluation_validation_handler)
    app.add_exception_handler(ReGenRAGError, regenrag_error_handler)
    app.add_exception_handler(StarletteHTTPException, http_exception_handler)
    app.add_exception_handler(RequestValidationError, request_validation_exception_handler)
    app.add_exception_handler(Exception, general_exception_handler)

    # Metrics endpoint
    @app.get("/metrics")
    def metrics_endpoint(request: Request):
        """Application metrics endpoint (JSON format), optionally token-gated."""
        if not settings.metrics_enabled:
            return create_error_response(
                request,
                status_code=404,
                error_type="NotFound",
                message="Metrics endpoint is disabled",
                detail="Not Found",
            )
        if settings.metrics_token:
            auth = request.headers.get("Authorization", "")
            expected = f"Bearer {settings.metrics_token}"
            if not hmac.compare_digest(auth, expected):
                return create_error_response(
                    request,
                    status_code=401,
                    error_type="Unauthorized",
                    message="Valid bearer token required for metrics",
                    detail="Unauthorized",
                )
        metrics = get_metrics()
        return JSONResponse(content=metrics_to_dict(metrics))

    app.include_router(health.router)
    app.include_router(auth_router)
    app.include_router(api_router)

    return app


def metrics_to_dict(metrics) -> dict:
    """Convert metrics to a JSON-serializable dict."""
    import time

    return {
        "timestamp": time.time(),
        "http": {
            "requests_total": metrics.http_requests_total.get(),
            "request_duration_seconds": metrics.http_request_duration_seconds.summary(),
            "requests_by_status": {str(k): v.get() for k, v in metrics.http_requests_by_status.copy().items()},
        },
        "rag": {
            "requests_total": metrics.rag_requests_total.get(),
            "request_duration_seconds": metrics.rag_request_duration_seconds.summary(),
            "retrieval_latency_seconds": metrics.rag_retrieval_latency_seconds.summary(),
            "grading_latency_seconds": metrics.rag_grading_latency_seconds.summary(),
            "generation_latency_seconds": metrics.rag_generation_latency_seconds.summary(),
            "grounding_latency_seconds": metrics.rag_grounding_latency_seconds.summary(),
            "retry_count_total": metrics.rag_retry_count_total.get(),
            "healing_count_total": metrics.rag_healing_count_total.get(),
            "failure_by_category": {k: v.get() for k, v in metrics.rag_failure_by_category.copy().items()},
        },
    }


app = create_app()
