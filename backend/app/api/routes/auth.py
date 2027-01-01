"""Login and workspace authorization for the browser and API clients."""

from collections.abc import Callable
from functools import partial

import anyio
from fastapi import APIRouter, BackgroundTasks, Depends, Request, Response
from sqlalchemy.orm import Session as DbSession

from app.api.schemas import AccountEmail, AccountPassword, Credentials, VerifyAccount
from app.core import auth
from app.core.config import settings
from app.core.exceptions import AccessError
from app.db.database import get_db
from app.db.ownership import scope_workspace
from app.services import account_mail, account_service

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


def require_email_accounts(request: Request) -> None:
    auth.require_write_header(request)
    if not settings.email_accounts_enabled:
        raise AccessError(403, "Email accounts are disabled.")


def require_workspace(request: Request, db: DbSession = Depends(get_db)) -> None:
    user = auth.current_user(request) if settings.auth_required else None
    if settings.auth_required:
        if not user:
            raise AccessError(401, "Sign in to access this workspace.")
        auth.require_write_header(request)
    scope_workspace(db, user.owner_id if user else None)


@router.get("/session")
def session(request: Request) -> dict[str, str | bool | None]:
    user = auth.current_user(request)
    info: dict[str, str | bool | None] = {
        "required": settings.auth_required, "username": user.username if user else None,
    }
    if settings.email_accounts_enabled:
        info.update(email_accounts=True, operator_login=bool(settings.app_users),
                    local_mail=settings.app_env == "development" and not settings.smtp_host)
    return info


@router.post("/login")
def sign_in(payload: Credentials, request: Request, response: Response,
            db: DbSession = Depends(get_db)) -> dict[str, str]:
    username = account_service.sign_in(db, request, response, payload.username, payload.password.get_secret_value())
    return {"username": username}


@router.post("/logout", status_code=204, response_model=None)
def sign_out(request: Request, response: Response) -> None:
    auth.logout(request, response)


email_routes = APIRouter(dependencies=[Depends(require_email_accounts)])


def queue_mail(request: Request, tasks: BackgroundTasks, job: Callable[[], None]) -> None:
    # Wait asynchronously. Blocking on a semaphore inside a sync task would
    # occupy the same shared worker pool used by normal requests.
    tasks.add_task(anyio.to_thread.run_sync, job, limiter=request.app.state.mail_limiter)


@email_routes.post("/signup", status_code=202)
def signup(payload: AccountEmail, request: Request, tasks: BackgroundTasks,
           db: DbSession = Depends(get_db)) -> dict[str, bool]:
    queue_mail(request, tasks, partial(account_service.send_link, db.get_bind(), payload.email, "verify"))
    return {"accepted": True}


@email_routes.post("/forgot-password", status_code=202)
def forgot_password(payload: AccountEmail, request: Request, tasks: BackgroundTasks,
                    db: DbSession = Depends(get_db)) -> dict[str, bool]:
    queue_mail(request, tasks, partial(account_service.send_link, db.get_bind(), payload.email, "reset"))
    return {"accepted": True}


@email_routes.post("/verify-email", status_code=204, response_model=None)
def verify_email(payload: VerifyAccount, request: Request, response: Response,
                 db: DbSession = Depends(get_db)) -> None:
    user = account_service.finish_link(db, "verify", payload.token.get_secret_value(),
                                       payload.password.get_secret_value(), email=payload.email)
    auth.start_session(request, response, auth.Identity(user.owner_id, user.email))


@email_routes.post("/reset-password", status_code=204, response_model=None)
def reset_password(payload: AccountPassword, request: Request, tasks: BackgroundTasks,
                   db: DbSession = Depends(get_db)) -> None:
    user = account_service.finish_link(db, "reset", payload.token.get_secret_value(), payload.password.get_secret_value())
    queue_mail(request, tasks, partial(
        account_mail.deliver, user.email, "Your ReGenRAG password changed",
        "Your password was reset. All devices have been signed out. "
        "If this wasn't you, use Forgot password immediately and secure your email account.",
    ))


router.include_router(email_routes)
