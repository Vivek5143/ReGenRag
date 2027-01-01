"""Email ownership is proven before a password or workspace is assigned."""

import hashlib
import secrets
from datetime import datetime, timedelta, timezone
from typing import Literal

from fastapi import Request, Response
from sqlalchemy import delete, select
from sqlalchemy.dialects.postgresql import insert
from sqlalchemy.engine import Engine
from sqlalchemy.orm import Session

from app.core import auth
from app.core.config import settings
from app.core.exceptions import AccessError
from app.core.logging import get_logger
from app.db.models.account import AccountLink, UserAccount
from app.services import account_mail

logger = get_logger(__name__)
Purpose = Literal["verify", "reset"]
LINK_LIFETIME = timedelta(minutes=30)
RESEND_DELAY = timedelta(minutes=1)


def sign_in(db: Session, request: Request, response: Response, username: str, password: str) -> str:
    auth.require_write_header(request)
    user = None
    if settings.email_accounts_enabled and "@" in username:
        try:
            username = account_mail.normalize_email(username)
        except ValueError:
            pass  # Still perform the same password check for an invalid address.
        else:
            # Serialize password verification with reset until the session is issued.
            user = db.scalar(select(UserAccount).where(UserAccount.email == username).with_for_update())
    auth.login(request, response, username, password,
               owner_id=user.owner_id if user else None,
               credentials=(user.password_salt, user.password_hash) if user else None)
    return username


def _digest(token: str) -> bytes:
    return hashlib.sha256(token.encode()).digest()


def send_link(engine: Engine, email: str, purpose: Purpose) -> None:
    """Do account lookup and delivery after returning the same response to all callers."""
    token = secrets.token_urlsafe(32)
    now = datetime.now(timezone.utc)
    try:
        with Session(engine) as db, db.begin():
            registered = db.scalar(select(UserAccount.id).where(UserAccount.email == email)) is not None
            if (purpose == "verify" and registered) or (purpose == "reset" and not registered):
                return
            # A new email supersedes the last link. Throttle resends atomically,
            # even when several requests arrive from different addresses.
            statement = insert(AccountLink).values(
                email=email, purpose=purpose, token_hash=_digest(token), expires_at=now + LINK_LIFETIME,
            )
            updated = db.scalar(statement.on_conflict_do_update(
                index_elements=[AccountLink.email, AccountLink.purpose],
                set_={"token_hash": statement.excluded.token_hash, "expires_at": statement.excluded.expires_at},
                where=AccountLink.expires_at <= now + LINK_LIFETIME - RESEND_DELAY,
            ).returning(AccountLink.purpose))
            if not updated:
                return
    except Exception as exc:
        logger.error("account_link_failed error_type=%s", type(exc).__name__)
        return

    # A URL fragment stays out of HTTP request logs. Only a POST with a new
    # password can consume a link, so mail scanners can safely open it.
    url = f"{settings.backend_cors_origins[0]}/#{purpose}={token}"
    action = "Verify your email and create your ReGenRAG account" if purpose == "verify" else "Reset your ReGenRAG password"
    account_mail.deliver(email, action, (
        f"{action} using this link.\n\n{url}\n\n"
        "This link expires in 30 minutes and works once. Only the most recent link works.\n"
        "If you did not request this email, you can ignore it."
    ))


def finish_link(db: Session, purpose: Purpose, token: str, password: str,
                *, email: str | None = None) -> UserAccount:
    """Redeem and change the account in one transaction. Rollback preserves unused links."""
    invalid = AccessError(400, "This link is invalid or expired. Request a new link.")
    recipient = db.scalar(delete(AccountLink).where(
        AccountLink.purpose == purpose, AccountLink.token_hash == _digest(token),
        AccountLink.expires_at > datetime.now(timezone.utc),
    ).returning(AccountLink.email))
    if not recipient or (purpose == "verify" and email != recipient):
        raise invalid
    user = db.scalar(select(UserAccount).where(UserAccount.email == recipient).with_for_update())
    if purpose == "verify":
        if user:
            raise invalid
        user = UserAccount(email=recipient)
        db.add(user)
    elif not user:
        raise invalid
    user.password_salt, user.password_hash = auth.hash_password(password)
    db.commit()
    if purpose == "reset":
        auth.revoke_sessions(user.owner_id)
    return user
