"""Tests for the evaluation runners."""

import pytest
import uuid
from pathlib import Path
from unittest.mock import MagicMock

from app.evaluation.baseline_runner import run_baseline
from app.evaluation.regenrag_runner import run_regenrag
from app.evaluation.model import EvalCase
from app.evaluation.dataset import load_cases, save_cases
from app.evaluation.main import _prepare_cases, _run_evaluation
from app.evaluation.result import EvalResult
from app.retrieval.vector_store import RetrievedChunk
from tests.factories import pdf_bytes


def test_bundled_cases_use_uploaded_session_and_real_labels(client, db_session, monkeypatch):
    session = client.post("/api/v1/sessions").json()
    session_id = uuid.UUID(session["session_id"])
    pdf = pdf_bytes(
        "Professional Summary: Billing Executive and Purchase Executive.",
        "Software: SAP, Oracle and Excel.",
    )
    upload = client.post(
        f"/api/v1/sessions/{session_id}/documents",
        files={"file": ("ARATI_DHURI.pdf", pdf, "application/pdf")},
    )
    assert upload.status_code == 201
    cases = load_cases(Path(__file__).resolve().parents[3] / "data/evaluation/cases.json")
    prepared = _prepare_cases(db_session, cases, session_id)
    assert all(case.session_id == session_id for case in prepared)
    assert [len(case.relevant_chunk_ids) for case in prepared] == [1, 1, 0, 1, 1, 0]
    assert prepared[0].relevant_chunk_ids != prepared[4].relevant_chunk_ids
    with pytest.raises(ValueError, match="needs evidence labels"):
        _prepare_cases(db_session, [EvalCase(id="unlabelled", query="Where?")], session_id)
    with pytest.raises(ValueError, match="unmatched evidence phrase"):
        wrong_pdf = EvalCase(id="wrong", query="Where?", relevant_phrases=["Missing label"])
        _prepare_cases(db_session, [wrong_pdf], session_id)

    # Exercise both real runners without provider calls or model downloads.
    from app.generation import llm
    from app.retrieval import retriever
    from app.db.models.document_chunk import DocumentChunk

    for chunk in db_session.query(DocumentChunk).all():
        chunk.embedding = [1.0] + [0.0] * 383
    db_session.commit()
    monkeypatch.setattr(retriever, "embed_query", lambda _: [1.0] + [0.0] * 383)
    fake = MagicMock()
    fake.complete.return_value = '{"relevant": true, "score": 1.0}'
    monkeypatch.setattr(llm, "_client", fake)
    report = _run_evaluation(cases, db_session=db_session, session_id=session_id)
    assert [row.case_id for row in report.per_case_comparisons] == [case.id for case in cases]
    assert report.per_case_comparisons[0].regen_hit_rate == 1.0
    assert report.per_case_comparisons[4].baseline_hit_rate == 1.0
    # The baseline has no grounding judge. Equal retrieval is still a tie.
    assert report.per_case_comparisons[0].status == "Unchanged"


def test_named_case_requires_session_and_round_trips(tmp_path):
    case = EvalCase(id="question-1", query="Where?", metadata={"category": "A"})
    with pytest.raises(ValueError, match="--session-id"):
        case.resolve_session_id()
    case.session_id = uuid.uuid4()
    path = tmp_path / "named.json"
    save_cases([case], path)
    loaded = load_cases(path)[0]
    assert loaded.resolve_session_id() == case.session_id
    assert loaded.id == case.id


def test_unknown_session_does_not_produce_zero_scored_report(db_session):
    from app.core.exceptions import SessionNotFoundError

    case = EvalCase(id="question-1", query="Where?", session_id=uuid.uuid4())
    with pytest.raises(SessionNotFoundError):
        _run_evaluation([case], db_session=db_session)


@pytest.fixture
def mock_db():
    return MagicMock()


@pytest.fixture
def sample_case():
    return EvalCase(
        id=str(uuid.uuid4()),
        query="What is the capital of France?",
        expected_answer="Paris",
        relevant_chunk_ids=[uuid.uuid4()],
        metadata={"category": "A"}
    )


def test_run_baseline(mock_db, sample_case, monkeypatch):
    """Test baseline runner returns expected EvalResult."""
    mock_chunks = [
        RetrievedChunk(
            chunk_id=sample_case.relevant_chunk_ids[0],
            document_id=uuid.uuid4(),
            chunk_index=0,
            page_number=1,
            content="Paris is the capital of France.",
            score=0.9
        )
    ]

    # Mock dependencies
    monkeypatch.setattr("app.retrieval.retriever.retrieve", lambda *args, **kwargs: mock_chunks)
    monkeypatch.setattr("app.generation.generator.generate_answer", lambda q, c: "Paris")

    result = run_baseline(mock_db, sample_case)

    assert isinstance(result, EvalResult)
    assert result.case_id == sample_case.id
    assert result.hit_rate == 1.0
    assert result.mrr == 1.0
    assert result.ndcg == 1.0
    assert result.grounding_score is None
    assert result.rewritten_query is None
    assert result.attempts == 1


def test_run_regenrag(mock_db, sample_case, monkeypatch):
    """Test ReGenRAG runner returns expected EvalResult with healing metadata."""
    from app.services.rag_service import RagAnswer, RagSource

    mock_rag_answer = RagAnswer(
        answer="Paris",
        sources=[
            RagSource(
                document_id=uuid.uuid4(),
                chunk_id=sample_case.relevant_chunk_ids[0],
                chunk_index=0,
                page_number=1,
                score=0.9
            )
        ],
        grounding_score=0.95,
        attempts=1,
        healed=False,
        rewritten_query=None,
        healing_steps=[],
        retry_exhausted=False
    )

    # Mock rag_service.answer_question at the module where it's used
    monkeypatch.setattr("app.services.rag_service.answer_question", lambda *args, **kwargs: mock_rag_answer)

    result = run_regenrag(mock_db, sample_case)

    assert isinstance(result, EvalResult)
    assert result.case_id == sample_case.id
    assert result.hit_rate == 1.0
    assert result.grounding_score == 0.95
    assert result.attempts == 1
    assert result.rewritten_query is None
    assert result.healing_steps == []


def test_run_regenrag_with_recovery(mock_db, sample_case, monkeypatch):
    """Test ReGenRAG runner with a recovered case (rewrite)."""
    from app.services.rag_service import RagAnswer, RagSource, HealingStep, HealingAction

    mock_rag_answer = RagAnswer(
        answer="Paris",
        sources=[
            RagSource(
                document_id=uuid.uuid4(),
                chunk_id=sample_case.relevant_chunk_ids[0],
                chunk_index=0,
                page_number=1,
                score=0.9
            )
        ],
        grounding_score=0.8,
        attempts=2,
        healed=True,
        rewritten_query="Capital city of France",
        healing_steps=[
            HealingStep(attempt=1, action=HealingAction.QUERY_REWRITE, details="Initial retrieval poor")
        ],
        retry_exhausted=False
    )

    monkeypatch.setattr("app.services.rag_service.answer_question", lambda *args, **kwargs: mock_rag_answer)

    result = run_regenrag(mock_db, sample_case)

    assert result.rewritten_query == "Capital city of France"
    assert result.attempts == 2
    assert result.healing_steps == mock_rag_answer.healing_steps
