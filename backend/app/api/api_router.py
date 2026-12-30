"""Versioned API router."""

from fastapi import APIRouter, Depends

from app.api.routes.auth import require_workspace

from app.api.routes import documents, evaluation, query, sessions

api_router = APIRouter(prefix="/api/v1", dependencies=[Depends(require_workspace)])
api_router.include_router(sessions.router)
api_router.include_router(documents.router)
api_router.include_router(query.router)
api_router.include_router(evaluation.router)
