"""Document endpoints: upload and inspect documents within a session."""

import uuid

from fastapi import APIRouter, Depends, File, UploadFile, status
from sqlalchemy import func, select
from sqlalchemy.orm import Session as DbSession
from sqlalchemy.orm import selectinload

from app.api.schemas import DocumentResponse
from app.core.exceptions import SessionNotFoundError
from app.db import models
from app.db.database import get_db
from app.db.models.document_chunk import DocumentChunk
from app.services import document_service, ingestion_service

router = APIRouter(prefix="/sessions/{session_id}/documents", tags=["documents"])


@router.post(
    "",
    response_model=DocumentResponse,
    status_code=status.HTTP_201_CREATED,
    summary="Upload and process a PDF in a session",
)
def upload_document(
    session_id: uuid.UUID,
    file: UploadFile = File(...),
    db: DbSession = Depends(get_db),
):
    document = document_service.upload_document(db, session_id, file)
    document = ingestion_service.ingest_document(db, document)
    return _to_response(document, chunk_count=_count_chunks(db, document.id))


@router.get(
    "",
    response_model=list[DocumentResponse],
    summary="List documents in a session",
)
def list_documents(session_id: uuid.UUID, db: DbSession = Depends(get_db)):
    # Ensure the session exists (404 via global handler otherwise).
    session = db.get(models.Session, session_id)
    if session is None:
        raise SessionNotFoundError(f"Session {session_id} not found")
    documents = db.scalars(
        select(models.Document)
        .where(models.Document.session_id == session_id)
        .options(selectinload(models.Document.chunks))
    ).all()
    return [_to_response(doc, chunk_count=len(doc.chunks)) for doc in documents]


def _count_chunks(db: DbSession, document_id) -> int:
    return (
        db.scalar(
            select(func.count())
            .select_from(DocumentChunk)
            .where(DocumentChunk.document_id == document_id)
        )
        or 0
    )


def _to_response(doc, chunk_count: int = 0) -> DocumentResponse:
    return DocumentResponse(
        document_id=doc.id,
        session_id=doc.session_id,
        filename=doc.filename,
        status=doc.status,
        file_size=doc.file_size,
        chunk_count=chunk_count,
        created_at=doc.created_at,
        processed_at=doc.processed_at,
    )