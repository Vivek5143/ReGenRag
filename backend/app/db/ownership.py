"""Apply ownership checks to request and job sessions, including aggregate queries."""

from sqlalchemy import event, select
from sqlalchemy.orm import ORMExecuteState, Session as DbSession, with_loader_criteria

from app.db.models.document import Document
from app.db.models.document_chunk import DocumentChunk
from app.db.models.evaluation import (
    EvaluationDataset, EvaluationQuestion, EvaluationResult, EvaluationRun,
)
from app.db.models.session import Session


def scope_workspace(db: DbSession, owner: str | None) -> None:
    """Unassigned legacy rows are accessible only in local unauthenticated mode."""
    db.info["owner_id"] = owner
    sessions = Session.__table__.c
    docs = Document.__table__.c
    datasets = EvaluationDataset.__table__.c
    runs = EvaluationRun.__table__.c
    session_ids = select(sessions.id).where(sessions.owner_id == owner)
    dataset_ids = select(datasets.id).where(datasets.owner_id == owner)
    rules = (
        (Session, Session.owner_id == owner),
        (Document, Document.session_id.in_(session_ids)),
        (DocumentChunk, DocumentChunk.document_id.in_(
            select(docs.id).where(docs.session_id.in_(session_ids))
        )),
        (EvaluationDataset, EvaluationDataset.owner_id == owner),
        (EvaluationQuestion, EvaluationQuestion.dataset_id.in_(dataset_ids)),
        (EvaluationRun, EvaluationRun.dataset_id.in_(dataset_ids)),
        (EvaluationResult, EvaluationResult.run_id.in_(
            select(runs.id).where(runs.dataset_id.in_(dataset_ids))
        )),
    )
    options = [
        with_loader_criteria(model, condition, include_aliases=True, propagate_to_loaders=False)
        for model, condition in rules
    ]

    @event.listens_for(db, "do_orm_execute")
    def restrict_to_owner(state: ORMExecuteState) -> None:
        if state.is_select or state.is_update or state.is_delete:
            state.statement = state.statement.options(*options)
