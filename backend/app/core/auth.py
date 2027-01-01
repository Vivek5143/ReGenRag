"""Password checks and opaque browser sessions for one API worker."""

import getpass
import hashlib
import hmac
import re
import secrets
import threading
import time
from dataclasses import dataclass
from urllib.parse import urlsplit

from fastapi import Request, Response
from sqlalchemy.engine import make_url

from app.core.config import settings
from app.core.exceptions import AccessError

COOKIE = "__Host-regenrag"
LOGIN_TTL_SECONDS = 8 * 3600
_NAME = re.compile(r"[a-zA-Z0-9_.-]{1,64}")


@dataclass(frozen=True)
class Identity:
    owner_id: str
    username: str


_sessions: dict[str, tuple[Identity, float]] = {}
_lock = threading.Lock()
_hash_slots = threading.BoundedSemaphore(2)


def _derive(password: str, salt: bytes) -> bytes:
    if not _hash_slots.acquire(blocking=False):
        raise AccessError(429, "Please wait a moment before trying again.")
    try:
        return hashlib.scrypt(password.encode(), salt=salt, n=32768, r=8, p=3,
                              dklen=32, maxmem=64 * 1024 * 1024)
    finally:
        _hash_slots.release()


def hash_password(password: str) -> tuple[bytes, bytes]:
    if not 15 <= len(password) <= 256:
        raise ValueError("Use a password of 15 to 256 characters.")
    salt = secrets.token_bytes(16)
    return salt, _derive(password, salt)


def password_record(username: str, password: str) -> str:
    if not _NAME.fullmatch(username) or not 15 <= len(password) <= 256:
        raise ValueError("Use a valid account name and a password of 15 to 256 characters.")
    salt, digest = hash_password(password)
    return f"{username}:{salt.hex()}:{digest.hex()}"


def _accounts() -> dict[str, tuple[bytes, bytes]]:
    accounts = {}
    for record in settings.app_users.split(","):
        parts = record.strip().split(":")
        if (len(parts) != 3 or not _NAME.fullmatch(parts[0]) or parts[0] in accounts
                or not re.fullmatch("[0-9a-f]{32}", parts[1])
                or not re.fullmatch("[0-9a-f]{64}", parts[2])):
            raise RuntimeError("Set APP_USERS with unique records from python -m app.core.auth.")
        accounts[parts[0]] = (bytes.fromhex(parts[1]), bytes.fromhex(parts[2]))
    return accounts


def validate_deployment() -> None:
    """Reject unsafe settings before serving any production traffic."""
    if settings.app_env not in {"development", "test", "production"}:
        raise RuntimeError("APP_ENV must be development, test or production.")
    if settings.app_users:
        _accounts()
    if settings.email_accounts_enabled:
        from app.services.account_mail import validate_configuration
        validate_configuration()
    if settings.app_env != "production":
        return
    if not settings.auth_required:
        raise RuntimeError("Enable email accounts or configure APP_USERS.")
    origins = settings.backend_cors_origins
    if not origins or any(
        not origin.startswith("https://") or "*" in origin or not urlsplit(origin).hostname
        or origin != "https://" + urlsplit(origin).netloc or urlsplit(origin).username
        for origin in origins
    ):
        raise RuntimeError("Set explicit HTTPS origins in BACKEND_CORS_ORIGINS.")
    if settings.metrics_enabled and len(settings.metrics_token.strip()) < 32:
        raise RuntimeError("Disable metrics or set a strong METRICS_TOKEN.")
    if settings.rate_limit_requests_per_minute < 1 or settings.session_cleanup_interval_seconds < 1:
        raise RuntimeError("Enable rate limiting and periodic session cleanup in production.")
    try:
        url = make_url(settings.database_url)
    except Exception:
        raise RuntimeError("Set a valid production DATABASE_URL.") from None
    if url.get_backend_name() != "postgresql" or len(url.password or "") < 16:
        raise RuntimeError("Use a separate PostgreSQL password of at least 16 characters.")
    from app.generation.llm import get_llm_client
    for stage in ("relevance", "rewriting", "generation", "verification", "ragas"):
        get_llm_client(stage)


def require_write_header(request: Request) -> None:
    if request.method not in {"GET", "HEAD", "OPTIONS"} and request.headers.get("X-ReGenRAG") != "1":
        raise AccessError(403, "Use the signed-in application to submit this request.")


def current_user(request: Request) -> Identity | None:
    token = request.cookies.get(COOKIE, "")
    with _lock:
        session = _sessions.get(token)
        if session and session[1] > time.monotonic():
            return session[0]
        _sessions.pop(token, None)
    return None


def revoke_sessions(owner_id: str) -> None:
    with _lock:
        for token, (user, _) in list(_sessions.items()):
            if user.owner_id == owner_id:
                del _sessions[token]


def login(request: Request, response: Response, username: str, password: str,
          *, owner_id: str | None = None, credentials: tuple[bytes, bytes] | None = None) -> None:
    require_write_header(request)
    if not settings.auth_required:
        raise AccessError(403, "Account login is disabled.")
    if settings.app_users and owner_id is None:
        credentials = _accounts().get(username)
    salt, expected = credentials or (bytes(16), bytes(32))
    if not hmac.compare_digest(_derive(password, salt), expected) or not credentials:
        raise AccessError(401, "Incorrect email, username or password.")
    start_session(request, response, Identity(owner_id or username, username))


def start_session(request: Request, response: Response, identity: Identity) -> None:
    now = time.monotonic()
    token = secrets.token_urlsafe(32)
    with _lock:
        for old, (_, expires) in list(_sessions.items()):
            if expires <= now:
                del _sessions[old]
        _sessions.pop(request.cookies.get(COOKIE, ""), None)
        _sessions[token] = (identity, now + LOGIN_TTL_SECONDS)
    response.set_cookie(COOKIE, token, secure=True, httponly=True,
                        samesite="strict", path="/", max_age=LOGIN_TTL_SECONDS)


def logout(request: Request, response: Response) -> None:
    require_write_header(request)
    with _lock:
        _sessions.pop(request.cookies.get(COOKIE, ""), None)
    response.delete_cookie(COOKIE, secure=True, httponly=True, samesite="strict", path="/")


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description="Create one APP_USERS entry.")
    parser.add_argument("username")
    args = parser.parse_args()
    first = getpass.getpass("Password (15 to 256 characters): ")
    if first != getpass.getpass("Confirm password: "):
        parser.error("Passwords differ.")
    print(password_record(args.username, first))
