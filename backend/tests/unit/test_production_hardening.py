"""Tests for production hardening controls."""

from __future__ import annotations

import io

import pytest
from fastapi import UploadFile
from fastapi.testclient import TestClient

from app.core import middleware
from app.core.config import Settings, settings
from app.core.exceptions import DocumentValidationError
from app.core.middleware import reset_rate_limiter
from app.main import create_app
from app.services import document_service, session_service


def test_cors_origins_parses_comma_separated_and_json():
    csv_cfg = Settings(
        backend_cors_origins="https://app.example.com, https://admin.example.com"
    )
    assert csv_cfg.backend_cors_origins == [
        "https://app.example.com",
        "https://admin.example.com",
    ]

    json_cfg = Settings(backend_cors_origins='["https://app.example.com"]')
    assert json_cfg.backend_cors_origins == ["https://app.example.com"]


def test_upload_rejects_non_pdf_magic_bytes(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "upload_dir", tmp_path)
    session = session_service.create_session(db_session)
    fake_pdf = UploadFile(
        filename="disguised.pdf",
        file=io.BytesIO(b"MZ fake executable bytes"),
        headers={"content-type": "application/pdf"},
    )
    with pytest.raises(DocumentValidationError, match="not a valid PDF"):
        document_service.upload_document(db_session, session.id, fake_pdf)
    # Rejected upload leaves no file or empty session dir behind.
    assert list(tmp_path.iterdir()) == []


def test_upload_rejects_empty_file(db_session, tmp_path, monkeypatch):
    monkeypatch.setattr(settings, "upload_dir", tmp_path)
    session = session_service.create_session(db_session)
    empty_pdf = UploadFile(
        filename="empty.pdf",
        file=io.BytesIO(b""),
        headers={"content-type": "application/pdf"},
    )
    with pytest.raises(DocumentValidationError, match="not a valid PDF"):
        document_service.upload_document(db_session, session.id, empty_pdf)
    assert list(tmp_path.iterdir()) == []


def test_security_headers_applied_on_responses(client):
    res = client.get("/health")
    assert res.status_code == 200
    assert res.headers["x-content-type-options"] == "nosniff"
    assert res.headers["x-frame-options"] == "DENY"
    assert res.headers["referrer-policy"] == "no-referrer"
    assert res.headers["x-request-id"]

    api_res = client.post("/api/v1/sessions")
    assert api_res.status_code == 201
    assert api_res.headers["cache-control"] == "no-store"


def test_metrics_disabled_returns_404(monkeypatch):
    monkeypatch.setattr(settings, "metrics_enabled", False)
    c = TestClient(create_app())
    res = c.get("/metrics")
    assert res.status_code == 404
    assert res.json()["error"]["type"] == "NotFound"


def test_metrics_token_enforced_when_configured(monkeypatch):
    monkeypatch.setattr(settings, "metrics_enabled", True)
    monkeypatch.setattr(settings, "metrics_token", "secret-token")
    c = TestClient(create_app())
    assert c.get("/metrics").status_code == 401
    assert (
        c.get("/metrics", headers={"Authorization": "Bearer wrong"}).status_code == 401
    )
    assert (
        c.get("/metrics", headers={"Authorization": "Bearer secret-token"}).status_code
        == 200
    )


def test_rate_limit_enforced_and_health_exempt(monkeypatch):
    reset_rate_limiter()
    monkeypatch.setattr(settings, "rate_limit_requests_per_minute", 2)
    c = TestClient(create_app())
    try:
        # Health checks are exempt even past the limit.
        for _ in range(5):
            assert c.get("/health").status_code == 200
        # Non-exempt endpoint is limited to 2 requests/min.
        assert c.get("/metrics").status_code == 200
        assert c.get("/metrics").status_code == 200
        limited = c.get("/metrics")
        assert limited.status_code == 429
        assert limited.headers["retry-after"] == "60"
        assert limited.json()["error"]["type"] == "RateLimitExceeded"
    finally:
        reset_rate_limiter()


def test_auth_rate_limit_shares_monotonic_clock_during_pruning(monkeypatch):
    import collections

    reset_rate_limiter()
    monkeypatch.setattr(settings, "rate_limit_requests_per_minute", 3)
    monkeypatch.setattr(settings, "email_accounts_enabled", True)
    c = TestClient(create_app())
    try:
        assert c.get("/metrics").status_code == 200
        assert c.get("/metrics").status_code == 200
        c.post("/api/v1/auth/login", json={"username": "a", "password": "b"})
        with middleware._rate_limit_lock:
            global_ts = middleware._rate_limit_hits["testclient"][-1]
            auth_ts = middleware._rate_limit_hits["/api/v1/auth/login:testclient"][-1]
            assert abs(auth_ts - global_ts) < 5.0
            for i in range(1025):
                middleware._rate_limit_hits[f"198.51.100.{i}"] = collections.deque([global_ts - 120])
        assert not middleware._is_rate_limited("/api/v1/auth/login:other", 10, auth_ts + 0.1)
        with middleware._rate_limit_lock:
            assert "198.51.100.0" not in middleware._rate_limit_hits
            assert len(middleware._rate_limit_hits["testclient"]) == 3
        assert c.get("/metrics").status_code == 429
    finally:
        reset_rate_limiter()
