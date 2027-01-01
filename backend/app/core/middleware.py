"""Request ID middleware and global exception handlers."""

import collections
import threading
import time
import uuid
from typing import Callable

from fastapi import Request, Response, HTTPException
from fastapi.exceptions import RequestValidationError
from fastapi.responses import JSONResponse
from starlette.middleware.base import BaseHTTPMiddleware

from app.core.config import settings
from app.core.auth import current_user
from app.core.exceptions import (
    AccessError,
    ReGenRAGError,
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
)
from app.core.logging import get_logger
from app.core.metrics import get_metrics

logger = get_logger(__name__)

_RATE_LIMIT_WINDOW_SECONDS = 60.0
_RATE_LIMIT_EXEMPT_PATHS = frozenset({"/health", "/ready"})
_MAIL_PATHS = frozenset({
    "/api/v1/auth/signup", "/api/v1/auth/forgot-password", "/api/v1/auth/reset-password",
})
_AUTH_LIMIT_PATHS = _MAIL_PATHS | {"/api/v1/auth/login", "/api/v1/auth/verify-email"}
_rate_limit_lock = threading.Lock()
_rate_limit_hits: dict[str, collections.deque[float]] = collections.defaultdict(
    collections.deque
)


def reset_rate_limiter() -> None:
    """Clear in-memory rate-limit state (used by tests)."""
    with _rate_limit_lock:
        _rate_limit_hits.clear()


def _is_rate_limited(key: str, limit: int, now: float) -> bool:
    """Sliding-window check for a client, route or shared service budget."""
    cutoff = now - _RATE_LIMIT_WINDOW_SECONDS
    with _rate_limit_lock:
        if len(_rate_limit_hits) > 1024:
            stale = [ip for ip, q in _rate_limit_hits.items() if not q or q[-1] < cutoff]
            for ip in stale:
                del _rate_limit_hits[ip]
        bucket = _rate_limit_hits[key]
        while bucket and bucket[0] < cutoff:
            bucket.popleft()
        if len(bucket) >= limit:
            return True
        bucket.append(now)
        return False


class RequestIDMiddleware(BaseHTTPMiddleware):
    """Middleware to attach request ID, security headers, rate limit, and metrics."""

    async def dispatch(self, request: Request, call_next: Callable) -> Response:
        # Generate or extract request ID
        request_id = request.headers.get("X-Request-ID") or str(uuid.uuid4())
        request.state.request_id = request_id

        # Start timing
        start_time = time.time()
        monotonic_now = time.monotonic()

        client_ip = request.client.host if request.client else "unknown"
        limit = settings.rate_limit_requests_per_minute
        if limit > 0 and request.url.path not in _RATE_LIMIT_EXEMPT_PATHS:
            if _is_rate_limited(client_ip, limit, monotonic_now):
                response = create_error_response(
                    request,
                    status_code=429,
                    error_type="RateLimitExceeded",
                    message="Too many requests. Please try again later.",
                    detail="Rate limit exceeded",
                )
                response.headers["Retry-After"] = str(int(_RATE_LIMIT_WINDOW_SECONDS))
                response.headers["X-Request-ID"] = request_id
                _apply_security_headers(response, request.url.path)
                return response

        # Reject anonymous requests before FastAPI parses multipart uploads.
        # The router dependency also checks ownership and the write header.
        path = request.url.path.rstrip("/")
        if (settings.auth_required and path.startswith("/api/v1/")
                and not path.startswith("/api/v1/auth/") and not current_user(request)):
            response = create_error_response(request, 401, "AccessError", "Sign in to continue.")
            response.headers["X-Request-ID"] = request_id
            _apply_security_headers(response, path)
            return response
        if request.method == "POST" and path in _AUTH_LIMIT_PATHS and (
            _is_rate_limited(path + ":" + client_ip, 10, monotonic_now)
            or (path in _MAIL_PATHS and settings.email_accounts_enabled
                and _is_rate_limited("account-mail", settings.smtp_requests_per_minute, monotonic_now))
        ):
            response = create_error_response(request, 429, "RateLimitExceeded", "Try again in a minute.")
            response.headers["Retry-After"] = "60"
            response.headers["X-Request-ID"] = request_id
            _apply_security_headers(response, path)
            return response

        # Process request
        response = await call_next(request)

        # Calculate duration
        duration_ms = (time.time() - start_time) * 1000

        # Add request ID and security headers
        response.headers["X-Request-ID"] = request_id
        _apply_security_headers(response, request.url.path)

        # Record metrics
        metrics = get_metrics()
        metrics.http_requests_total.increment()
        metrics.http_request_duration_seconds.observe(duration_ms / 1000.0)
        metrics.http_requests_by_status[response.status_code].increment()

        # Log request completion with timing
        logger.info(
            "request completed",
            extra={
                "request_id": request_id,
                "method": request.method,
                "path": request.url.path,
                "status_code": response.status_code,
                "duration_ms": round(duration_ms, 2),
                "user_agent": request.headers.get("user-agent"),
                "client_ip": request.client.host if request.client else None,
            },
        )

        return response


def _apply_security_headers(response: Response, path: str) -> None:
    response.headers.setdefault("X-Content-Type-Options", "nosniff")
    response.headers.setdefault("X-Frame-Options", "DENY")
    response.headers.setdefault("Referrer-Policy", "no-referrer")
    if path.startswith("/api/"):
        response.headers.setdefault("Cache-Control", "no-store")


def create_error_response(
    request: Request,
    status_code: int,
    error_type: str,
    message: str,
    detail: str | None = None,
) -> JSONResponse:
    """Create standardized error response."""
    if status_code >= 500 and settings.app_env == "production":
        message = {
            "LLMError": "The language provider is unavailable. Please retry later.",
            "LLMConfigError": "The language provider is not configured. Contact the operator.",
            "DocumentProcessingError": "The PDF could not be processed. Check the file and retry.",
            "RetrievalError": "Document retrieval failed. Please retry later.",
        }.get(error_type, "An internal server error occurred.")
        detail = None
    return JSONResponse(
        status_code=status_code,
        content={
            "error": {
                "type": error_type,
                "message": message,
                "detail": detail,
                "request_id": getattr(request.state, "request_id", None),
                "timestamp": time.time(),
            }
        },
    )


# Exception handlers
async def access_error_handler(request: Request, exc: AccessError) -> JSONResponse:
    return create_error_response(request, exc.status_code, type(exc).__name__, str(exc))


async def session_not_found_handler(request: Request, exc: SessionNotFoundError) -> JSONResponse:
    return create_error_response(
        request,
        status_code=404,
        error_type="SessionNotFoundError",
        message=str(exc),
        detail=str(exc),
    )


async def session_not_active_handler(request: Request, exc: SessionNotActiveError) -> JSONResponse:
    return create_error_response(
        request,
        status_code=409,
        error_type="SessionNotActiveError",
        message=str(exc),
        detail=str(exc),
    )


async def document_not_found_handler(request: Request, exc: DocumentNotFoundError) -> JSONResponse:
    return create_error_response(
        request,
        status_code=404,
        error_type="DocumentNotFoundError",
        message=str(exc),
        detail=str(exc),
    )


async def document_validation_handler(request: Request, exc: DocumentValidationError) -> JSONResponse:
    return create_error_response(
        request,
        status_code=400,
        error_type="DocumentValidationError",
        message=str(exc),
        detail=str(exc),
    )


async def document_processing_handler(request: Request, exc: DocumentProcessingError) -> JSONResponse:
    return create_error_response(
        request,
        status_code=500,
        error_type="DocumentProcessingError",
        message=str(exc),
        detail=str(exc),
    )


async def no_processed_document_handler(request: Request, exc: NoProcessedDocumentError) -> JSONResponse:
    return create_error_response(
        request,
        status_code=404,
        error_type="NoProcessedDocumentError",
        message=str(exc),
        detail=str(exc),
    )


async def retrieval_error_handler(request: Request, exc: RetrievalError) -> JSONResponse:
    return create_error_response(
        request,
        status_code=500,
        error_type="RetrievalError",
        message=str(exc),
        detail=str(exc),
    )


async def llm_config_error_handler(request: Request, exc: LLMConfigError) -> JSONResponse:
    return create_error_response(
        request,
        status_code=503,
        error_type="LLMConfigError",
        message=str(exc),
        detail=str(exc),
    )


async def llm_error_handler(request: Request, exc: LLMError) -> JSONResponse:
    return create_error_response(
        request,
        status_code=502,
        error_type="LLMError",
        message=str(exc),
        detail=str(exc),
    )


async def evaluation_not_found_handler(
    request: Request, exc: EvaluationNotFoundError
) -> JSONResponse:
    return create_error_response(
        request,
        status_code=404,
        error_type="EvaluationNotFoundError",
        message=str(exc),
        detail=str(exc),
    )


async def evaluation_validation_handler(
    request: Request, exc: EvaluationValidationError
) -> JSONResponse:
    return create_error_response(
        request,
        status_code=400,
        error_type="EvaluationValidationError",
        message=str(exc),
        detail=str(exc),
    )


async def regenrag_error_handler(request: Request, exc: ReGenRAGError) -> JSONResponse:
    return create_error_response(
        request,
        status_code=500,
        error_type="ReGenRAGError",
        message=str(exc),
        detail=str(exc),
    )


async def http_exception_handler(request: Request, exc: HTTPException) -> JSONResponse:
    return create_error_response(
        request,
        status_code=exc.status_code,
        error_type="HTTPException",
        message=exc.detail,
        detail=getattr(exc, "detail", None),
    )


async def request_validation_exception_handler(request: Request, exc: RequestValidationError) -> JSONResponse:
    if request.url.path.rstrip("/").startswith("/api/v1/auth/"):
        # Restrict the client-facing detail to a known field, never a submitted value.
        fields = {"email", "username", "token", "password"}
        field = next((err["loc"][-1] for err in exc.errors()
                      if err["loc"] and err["loc"][-1] in fields), None)
        return create_error_response(request, 422, "RequestValidationError",
                                     "Invalid account details.", detail=field)

    # RequestValidationError doesn't have status_code, but we can use 422 (Unprocessable Entity)
    # Extract the error details for better debugging
    error_details = []
    for error in exc.errors():
        error_details.append(f"{'.'.join(str(x) for x in error['loc'])}: {error['msg']}")

    message = "Validation error: " + "; ".join(error_details)

    return create_error_response(
        request,
        status_code=422,
        error_type="RequestValidationError",
        message=message,
        detail=message,
    )


async def general_exception_handler(request: Request, exc: Exception) -> JSONResponse:
    # Log unexpected exceptions for debugging
    logger.error(
        "unhandled exception",
        extra={
            "request_id": getattr(request.state, "request_id", None),
            "exception_type": type(exc).__name__,
        },
    )
    return create_error_response(
        request,
        status_code=500,
        error_type="InternalServerError",
        message="An internal server error occurred",
        detail=None if settings.app_env == "production" else str(exc),
    )
