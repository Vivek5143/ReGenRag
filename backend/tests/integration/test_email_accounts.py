"""Public account lifecycle against an isolated database and a fake mailbox."""
import secrets
import threading
from collections.abc import Iterator
from concurrent.futures import ThreadPoolExecutor
from datetime import datetime, timedelta, timezone
from unittest.mock import patch
from urllib.parse import urlsplit
from uuid import UUID

import anyio
import httpx
import pytest
from fastapi.testclient import TestClient
from sqlalchemy import select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session, sessionmaker

from app.core import auth
from app.core.config import settings
from app.core.middleware import reset_rate_limiter
from app.db.models.account import AccountLink, UserAccount
from app.db.models.session import Session as Workspace
from app.services import account_mail, cleanup_service

API = "/api/v1"
AUTH = API + "/auth"
HEADERS = {"X-ReGenRAG": "1"}
EMAIL = "test+inbox@example.com"


@pytest.fixture
def mailbox(client: TestClient, monkeypatch: pytest.MonkeyPatch) -> Iterator[tuple[TestClient, list[str]]]:
    reset_rate_limiter()
    monkeypatch.setattr(settings, "email_accounts_enabled", True)
    monkeypatch.setattr(settings, "backend_cors_origins", ["https://web.example.com"])
    messages: list[str] = []
    monkeypatch.setattr(account_mail, "deliver", lambda recipient, subject, body: messages.append(body))
    with TestClient(client.app, base_url="https://testserver", headers=HEADERS) as browser:
        yield browser, messages
    reset_rate_limiter()


def request_link(browser: TestClient, messages: list[str], path: str, email: str = EMAIL) -> str:
    count = len(messages)
    reply = browser.post(AUTH + path, json={"email": email})
    assert reply.status_code == 202 and len(messages) == count + 1
    url = urlsplit(next(line for line in messages[-1].splitlines() if line.startswith("https://")))
    assert url.netloc == "web.example.com" and not url.query
    action, token = url.fragment.split("=")
    assert action == ("verify" if path == "/signup" else "reset")
    assert token not in reply.text
    return token


def register(browser: TestClient, messages: list[str], email: str = EMAIL) -> str:
    password = secrets.token_urlsafe(22)
    token = request_link(browser, messages, "/signup", email)
    payload = {"token": token, "password": password, "email": email}
    assert browser.post(AUTH + "/verify-email", json=payload).status_code == 204
    assert browser.post(AUTH + "/verify-email", json=payload).status_code == 400
    return password


def login(browser: TestClient, password: str, email: str = EMAIL) -> int:
    return browser.post(AUTH + "/login", json={"username": email, "password": password}).status_code


def test_signup_is_opt_in(client: TestClient) -> None:
    assert client.post(AUTH + "/signup", headers=HEADERS, json={"email": EMAIL}).status_code == 403


def test_verify_then_login_and_isolate_accounts(mailbox: tuple[TestClient, list[str]], db_session: Session) -> None:
    browser, messages = mailbox
    assert browser.get(AUTH + "/session").json()["email_accounts"]
    assert browser.get(API + "/evaluation/overview").status_code == 401
    token = request_link(browser, messages, "/signup", EMAIL.upper())
    assert db_session.scalar(select(UserAccount)) is None
    assert db_session.scalar(select(AccountLink.token_hash)) != token
    password = secrets.token_urlsafe(22)
    assert login(browser, password) == 401
    data = {"token": token, "password": password, "email": EMAIL}
    assert browser.post(AUTH + "/reset-password", json=data).status_code == 400
    assert browser.post(AUTH + "/verify-email", json={**data, "email": "other@example.com"}).status_code == 400
    assert browser.post(AUTH + "/verify-email", json=data).status_code == 204
    assert browser.get(AUTH + "/session").json()["username"] == EMAIL
    assert login(browser, password, EMAIL.upper()) == 200
    account = db_session.scalar(select(UserAccount))
    assert account and account.email == EMAIL and password.encode() != account.password_hash
    assert browser.get(AUTH + "/session").json()["username"] == EMAIL
    sid = browser.post(API + "/sessions").json()["session_id"]
    assert db_session.get(Workspace, UUID(sid)).owner_id == f"user:{account.id}"
    reset_rate_limiter()
    assert browser.post(AUTH + "/signup", json={"email": EMAIL}).status_code == 202
    assert len(messages) == 1
    assert browser.post(AUTH + "/logout").status_code == 204
    second = "other@example.com"
    assert login(browser, register(browser, messages, second), second) == 200
    assert browser.get(API + "/sessions/" + sid).status_code == 404
    assert browser.delete(API + "/sessions/" + sid).status_code == 404


def test_reset_revokes_all_sessions_and_preserves_ownership(mailbox: tuple[TestClient, list[str]]) -> None:
    browser, messages = mailbox
    old = register(browser, messages)
    assert login(browser, old) == 200
    sid = browser.post(API + "/sessions").json()["session_id"]
    with TestClient(browser.app, base_url="https://testserver", headers=HEADERS) as other:
        assert login(other, old) == 200
        token = request_link(browser, messages, "/forgot-password")
        assert other.get(API + "/sessions/" + sid).status_code == 200
        new = secrets.token_urlsafe(24)
        payload = {"token": token, "password": new}
        assert browser.post(AUTH + "/reset-password", json=payload).status_code == 204
        assert browser.post(AUTH + "/reset-password", json=payload).status_code == 400
        for device in (other, browser):
            assert device.get(API + "/sessions/" + sid).status_code == 401
        assert login(browser, old) == 401
        assert login(browser, new) == 200
        assert browser.get(API + "/sessions/" + sid).status_code == 200


def test_generic_replies_throttling_and_expiration(mailbox: tuple[TestClient, list[str]], db_session: Session) -> None:
    browser, messages = mailbox
    unknown = browser.post(AUTH + "/forgot-password", json={"email": EMAIL})
    assert unknown.status_code == 202 and not messages
    token = request_link(browser, messages, "/signup")
    reply = browser.post(AUTH + "/signup", json={"email": EMAIL.upper()})
    assert reply.status_code == 202 and reply.json() == unknown.json() and len(messages) == 1
    link = db_session.scalar(select(AccountLink))
    link.expires_at = datetime.now(timezone.utc) - timedelta(seconds=1)
    db_session.commit()
    payload = {"token": token, "password": secrets.token_urlsafe(24), "email": EMAIL}
    assert browser.post(AUTH + "/verify-email", json=payload).status_code == 400
    reset_rate_limiter()
    request_link(browser, messages, "/signup")
    assert browser.post(AUTH + "/verify-email", json=payload).status_code == 400


def test_validation_and_write_header(mailbox: tuple[TestClient, list[str]]) -> None:
    browser, messages = mailbox
    for name in ("signup", "forgot-password"):
        path = AUTH + "/" + name
        assert browser.post(path, headers={"X-ReGenRAG": ""}, json={"email": EMAIL}).status_code == 403
        assert browser.post(path, json={"email": "x\nBcc: victim@example.com"}).status_code == 422
    assert not messages
    token = request_link(browser, messages, "/signup")
    for name in ("verify-email", "reset-password"):
        path = AUTH + "/" + name
        data = {"password": secrets.token_urlsafe(24), "token": token, "email": EMAIL}
        assert browser.post(path, headers={"X-ReGenRAG": ""}, json=data).status_code == 403
        result = browser.post(path, json={**data, "password": "too-short"})
        assert result.status_code == 422 and token not in result.text and "too-short" not in result.text


def test_production_requires_mail_and_https(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(settings, "app_env", "production")
    monkeypatch.setattr(settings, "email_accounts_enabled", True)
    monkeypatch.setattr(settings, "backend_cors_origins", ["https://app.example.com"])
    monkeypatch.setattr(settings, "smtp_host", "")
    with pytest.raises(RuntimeError, match="SMTP"):
        auth.validate_deployment()
    monkeypatch.setattr(settings, "backend_cors_origins", ["http://localhost:5173"])
    with pytest.raises(RuntimeError, match="HTTPS"):
        auth.validate_deployment()


def test_operator_and_email_accounts_coexist(
    mailbox: tuple[TestClient, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    browser, messages = mailbox
    operator_password = secrets.token_urlsafe(24)
    monkeypatch.setattr(settings, "app_users", auth.password_record("reader", operator_password))
    state = browser.get(AUTH + "/session").json()
    assert state["operator_login"] and state["email_accounts"]
    assert login(browser, operator_password, "reader") == 200
    sid = browser.post(API + "/sessions").json()["session_id"]
    assert browser.post(AUTH + "/logout").status_code == 204
    password = register(browser, messages, "reader@example.com")
    assert login(browser, password, "reader@example.com") == 200
    assert browser.get(API + "/sessions/" + sid).status_code == 404
    assert login(browser, operator_password, "reader") == 200
    assert browser.get(API + "/sessions/" + sid).status_code == 200


def test_cleanup_only_removes_expired_links(engine: Engine, monkeypatch: pytest.MonkeyPatch) -> None:
    factory = sessionmaker(bind=engine)
    monkeypatch.setattr(cleanup_service, "get_session_local", lambda: factory)
    now = datetime.now(timezone.utc)
    with factory.begin() as db:
        for purpose, minutes in (("verify", -5), ("reset", 5)):
            db.add(AccountLink(email=EMAIL, purpose=purpose, token_hash=secrets.token_bytes(32),
                               expires_at=now + timedelta(minutes=minutes)))
    cleanup_service._sweep_expired_sessions()
    with factory() as db:
        assert db.scalars(select(AccountLink.purpose)).all() == ["reset"]


def test_bad_email_skips_query_but_checks_password(mailbox: tuple[TestClient, list[str]]) -> None:
    browser, _ = mailbox
    with patch.object(Session, "scalar") as lookup, patch.object(auth, "_derive", wraps=auth._derive) as derive:
        assert login(browser, secrets.token_urlsafe(24), "bad@") == 401
        lookup.assert_not_called()
        derive.assert_called_once()


@pytest.mark.parametrize("field", ["token", "password", "email"])
def test_verification_validation_identifies_field_only(mailbox: tuple[TestClient, list[str]], field: str) -> None:
    browser, _ = mailbox
    data = {"email": EMAIL, "token": secrets.token_urlsafe(32), "password": secrets.token_urlsafe(22)}
    response = browser.post(AUTH + "/verify-email", json={**data, field: ""})
    assert response.status_code == 422
    assert response.json()["error"]["detail"] == field
    assert not any(value in response.text for value in data.values())


def test_mail_budget_shared_across_routes_and_clients(
    mailbox: tuple[TestClient, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    browser, messages = mailbox
    monkeypatch.setattr(settings, "smtp_requests_per_minute", 1)
    request_link(browser, messages, "/signup")

    async def check_other_ip() -> None:
        transport = httpx.ASGITransport(app=browser.app, client=("192.0.2.1", 5001))
        async with httpx.AsyncClient(transport=transport, base_url="https://testserver", headers=HEADERS) as other:
            reply = await other.post(AUTH + "/forgot-password", json={"email": "different@example.com"})
            assert reply.status_code == 429 and reply.headers["Retry-After"] == "60"
            assert (await other.get(AUTH + "/session")).status_code == 200

    anyio.run(check_other_ip)
    assert len(messages) == 1


def test_mail_jobs_wait_outside_the_shared_worker_pool(
    mailbox: tuple[TestClient, list[str]], monkeypatch: pytest.MonkeyPatch,
) -> None:
    browser, _ = mailbox
    limiter = anyio.CapacityLimiter(1)
    monkeypatch.setattr(browser.app.state, "mail_limiter", limiter)
    started = threading.Event()
    release = threading.Event()
    delivered: list[str] = []

    def slow_delivery(recipient: str, subject: str, body: str) -> None:
        delivered.append(recipient)
        started.set()
        release.wait(10)

    monkeypatch.setattr(account_mail, "deliver", slow_delivery)
    with ThreadPoolExecutor(max_workers=2) as pool:
        first = pool.submit(browser.post, AUTH + "/signup", json={"email": EMAIL})
        try:
            assert started.wait(5)
            second = pool.submit(browser.post, AUTH + "/signup", json={"email": "two@example.com"})
            for _ in range(100):
                if limiter.statistics().tasks_waiting:
                    break
                release.wait(.02)
            assert limiter.statistics().tasks_waiting == 1 and delivered == [EMAIL]
            assert browser.get(AUTH + "/session").status_code == 200
        finally:
            release.set()
        assert first.result().status_code == second.result().status_code == 202
    assert delivered == [EMAIL, "two@example.com"]
