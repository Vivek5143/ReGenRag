"""Session lifecycle service.

A Session is the root of the product data model and everything related to
uploaded documents belongs to a session. This service owns the lifecycle:

    create -> (activity) -> close / expire -> cleanup

Rolling expiry: every interaction (touch) extends ``expires_at`` by
SESSION_TTL_MINUTES.
"""

import threading
import uuid
from collections.abc import Iterator
from contextlib import contextmanager
from contextvars import ContextVar
from datetime import datetime, timedelta, timezone

from sqlalchemy import Text, cast, func, select, update
from sqlalchemy.orm import Session as DbSession

from app.core.config import settings
from app.core.exceptions import SessionNotFoundError, SessionNotActiveError
from app.core.logging import get_logger
from app.db.enums import SessionStatus
from app.db.models.session import Session

logger = get_logger(__name__)
_HEARTBEAT_MAX_SECONDS = 60.0
_evaluation_sessions: ContextVar[frozenset[uuid.UUID]] = ContextVar(
    "evaluation_sessions", default=frozenset(),
)
# Same per-session key for evaluators and the expiry sweep on every worker.
_activity_key = func.hashtextextended(cast(Session.id, Text), 0)


def _now() -> datetime:
    return datetime.now(timezone.utc)


def _expiry_from(now: datetime) -> datetime:
    return now + timedelta(minutes=settings.session_ttl_minutes)


def create_session(db: DbSession) -> Session:
    """Create a new active session with a UUID id and a rolling expiry."""
    now = _now()
    session = Session(
        owner_id=db.info.get("owner_id"),
        created_at=now,
        last_activity=now,
        expires_at=_expiry_from(now),
        status=SessionStatus.ACTIVE,
    )
    db.add(session)
    db.commit()
    db.refresh(session)
    logger.info(
        "session created session_id=%s status=%s expires_at=%s",
        session.id, session.status.value, session.expires_at,
    )
    return session


def get_session(db: DbSession, session_id) -> Session:
    """Return a session by id, raising if it does not exist."""
    session = db.get(Session, session_id)
    if session is None:
        raise SessionNotFoundError(f"Session {session_id} not found")
    return session


def get_active_session(db: DbSession, session_id) -> Session:
    """Serialize an activity check and its subsequent touch with close/expiry."""
    session = db.get(Session, session_id, with_for_update=True, populate_existing=True)
    if session is None:
        raise SessionNotFoundError(f"Session {session_id} not found")
    if session.status != SessionStatus.ACTIVE or (
        session.expires_at <= _now() and session.id not in _evaluation_sessions.get()
    ):
        raise SessionNotActiveError(
            f"Session {session_id} is not active (status={session.status.value})"
        )
    return session


def record_activity(session: Session) -> None:
    """Extend a locked, already validated session in the caller's transaction."""
    now = _now()
    session.last_activity = now
    session.expires_at = _expiry_from(now)


def touch_session(db: DbSession, session: Session) -> Session:
    """Refresh a session's activity and extend its rolling expiry."""
    record_activity(session)
    db.commit()
    db.refresh(session)
    return session


@contextmanager
def evaluation_activity(db: DbSession, session_ids: set[uuid.UUID]) -> Iterator[None]:
    """Renew only live targets during long provider waits, even inside one metric."""
    if not session_ids:
        yield
        return

    # The heartbeat alone cannot run while the host is suspended. A shared
    # advisory lock excludes the expiry sweep even if it runs first on wake.
    # This transaction only owns advisory locks, never row locks. Its end
    # (including a worker disconnect) releases them without a stale RUNNING flag.
    with DbSession(bind=db.get_bind()) as guard, guard.begin():
        live_ids = frozenset(guard.scalars(
            select(Session.id, func.pg_advisory_xact_lock_shared(_activity_key))
            .where(Session.id.in_(session_ids), Session.status == SessionStatus.ACTIVE,
                   Session.expires_at > _now())
        ))
        token = _evaluation_sessions.set(live_ids)
        try:
            with _keep_alive(db, live_ids):
                yield
        finally:
            _evaluation_sessions.reset(token)


@contextmanager
def _keep_alive(db: DbSession, session_ids: frozenset[uuid.UUID]) -> Iterator[None]:
    bind = db.get_bind()
    stopped = threading.Event()
    interval = min(_HEARTBEAT_MAX_SECONDS, settings.session_ttl_minutes * 60 / 3)

    def renew() -> None:
        try:
            with DbSession(bind=bind) as worker, worker.begin():
                now = _now()
                # Do not block on a concurrent close or overwrite its status.
                live = (
                    select(Session.id)
                    .where(Session.id.in_(session_ids), Session.status == SessionStatus.ACTIVE,
                           Session.last_activity < now)
                    .with_for_update(skip_locked=True)
                )
                worker.execute(
                    update(Session).where(Session.id.in_(live))
                    .values(last_activity=now, expires_at=_expiry_from(now))
                    .execution_options(synchronize_session=False)
                )
        except Exception as exc:
            logger.warning("evaluation heartbeat failed error=%s", type(exc).__name__)

    def heartbeat() -> None:
        while not stopped.wait(interval):
            renew()

    thread = threading.Thread(target=heartbeat, name="evaluation-session-heartbeat", daemon=True)
    thread.start()
    try:
        yield
    finally:
        stopped.set()
        thread.join()
        renew()  # Restart the ordinary idle countdown before releasing the lock.


def close_session(db: DbSession, session_id) -> Session:
    """Mark a session CLOSED. Callers trigger content cleanup separately."""
    session = get_session(db, session_id)
    session.status = SessionStatus.CLOSED
    db.commit()
    db.refresh(session)
    logger.info("session closed session_id=%s", session.id)
    return session


def expire_sessions(db: DbSession, now: datetime | None = None) -> int:
    """Mark ACTIVE sessions past their expiry as EXPIRED. Returns the count."""
    now = now or _now()
    result = db.execute(
        update(Session)
        .where(Session.status == SessionStatus.ACTIVE, Session.expires_at <= now)
        .where(func.pg_try_advisory_xact_lock(_activity_key))
        .values(status=SessionStatus.EXPIRED)
    )
    db.commit()
    count = result.rowcount or 0
    if count:
        logger.info("sessions expired count=%s", count)
    return count
