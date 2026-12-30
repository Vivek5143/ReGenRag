"""Login and workspace authorization for the browser and API clients."""

from fastapi import APIRouter, Depends, Request, Response
from pydantic import BaseModel, Field, SecretStr
from sqlalchemy.orm import Session as DbSession

from app.core import auth
from app.core.config import settings
from app.core.exceptions import AccessError
from app.db.database import get_db
from app.db.ownership import scope_workspace

router = APIRouter(prefix="/api/v1/auth", tags=["auth"])


class Credentials(BaseModel):
    username: str = Field(min_length=1, max_length=64)
    password: SecretStr = Field(min_length=1, max_length=256)


def require_workspace(request: Request, db: DbSession = Depends(get_db)) -> None:
    username = auth.current_user(request) if settings.app_users else None
    if settings.app_users:
        if not username:
            raise AccessError(401, "Sign in to access this workspace.")
        auth.require_write_header(request)
    scope_workspace(db, username)


@router.get("/session")
def session(request: Request) -> dict[str, str | bool | None]:
    return {"required": bool(settings.app_users), "username": auth.current_user(request)}


@router.post("/login")
def sign_in(payload: Credentials, request: Request, response: Response) -> dict[str, str]:
    auth.login(request, response, payload.username, payload.password.get_secret_value())
    return {"username": payload.username}


@router.post("/logout", status_code=204, response_model=None)
def sign_out(request: Request, response: Response) -> None:
    auth.logout(request, response)
