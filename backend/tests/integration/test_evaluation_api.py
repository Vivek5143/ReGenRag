"""Integration tests for RAGAS evaluation datasets, runs, comparison, and export.

Mocks ``rag_service.answer_question`` and ``ragas_adapter.evaluate_sample`` so
zero live LLM calls or Gemini credits are spent.
"""

from __future__ import annotations

import uuid

from app.core.exceptions import LLMError
from app.db.enums import DocumentStatus
from app.db.models.document import Document
from app.db.models.document_chunk import DocumentChunk
from app.evaluation.answer_quality import AnswerQualityResult
from app.evaluation.ragas_adapter import RagasSampleScores
from app.services import evaluation_service, rag_service, session_service


def _seed_session_chunk(db):
    session = session_service.create_session(db)
    doc = Document(
        id=uuid.uuid4(),
        session_id=session.id,
        filename="resume.pdf",
        stored_filename="resume.pdf",
        content_type="application/pdf",
        file_size=10,
        storage_path=f"{session.id}/resume.pdf",
        status=DocumentStatus.PROCESSED,
    )
    db.add(doc)
    db.commit()
    chunk = DocumentChunk(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=0,
        page_number=1,
        content="Built ReGenRAG with FastAPI and pgvector.",
        meta={"section": "PROJECTS", "section_heading": "PROJECTS"},
        embedding=[1.0] + [0.0] * 383,
    )
    db.add(chunk)
    db.commit()
    return session, doc, chunk


def test_dataset_and_question_crud_and_validation(client):
    # Blank name rejected.
    bad = client.post("/api/v1/evaluation/datasets", json={"name": "   "})
    assert bad.status_code == 422

    # Create dataset.
    resp = client.post(
        "/api/v1/evaluation/datasets",
        json={"name": "Resume Benchmark", "description": "PDF QA set"},
    )
    assert resp.status_code == 201
    ds_id = resp.json()["id"]

    # Invalid source page rejected.
    bad_q = client.post(
        f"/api/v1/evaluation/datasets/{ds_id}/questions",
        json={"question": "Q?", "source_pages": [0]},
    )
    assert bad_q.status_code == 422

    # Add valid questions across categories.
    q1 = client.post(
        f"/api/v1/evaluation/datasets/{ds_id}/questions",
        json={
            "question": "What projects were built?",
            "reference_answer": "ReGenRAG",
            "reference_contexts": ["Built ReGenRAG"],
            "source_pages": [1],
            "expected_key_facts": ["ReGenRAG", "FastAPI"],
            "category": "COMPLETENESS",
            "difficulty": "medium",
        },
    )
    assert q1.status_code == 201
    q_id = q1.json()["id"]
    assert q1.json()["category"] == "COMPLETENESS"

    # Update question.
    upd = client.patch(
        f"/api/v1/evaluation/questions/{q_id}",
        json={"category": "TECHNICAL", "reference_answer": "ReGenRAG (FastAPI)"},
    )
    assert upd.status_code == 200
    assert upd.json()["category"] == "TECHNICAL"

    # List & get detail.
    detail = client.get(f"/api/v1/evaluation/datasets/{ds_id}")
    assert detail.status_code == 200
    assert detail.json()["question_count"] == 1
    assert len(detail.json()["questions"]) == 1

    # Delete question then dataset.
    assert client.delete(f"/api/v1/evaluation/questions/{q_id}").status_code == 204
    assert client.delete(f"/api/v1/evaluation/datasets/{ds_id}").status_code == 204
    assert client.get(f"/api/v1/evaluation/datasets/{ds_id}").status_code == 404


def test_run_execution_persistence_comparison_and_export(client, db_session, monkeypatch):
    session, doc, chunk = _seed_session_chunk(db_session)

    ds = client.post(
        "/api/v1/evaluation/datasets",
        json={"name": "Two-Run Comparison", "session_id": str(session.id), "document_id": str(doc.id)},
    ).json()
    ds_id = ds["id"]

    q1 = client.post(
        f"/api/v1/evaluation/datasets/{ds_id}/questions",
        json={
            "question": "Which project uses pgvector?",
            "reference_answer": "ReGenRAG uses pgvector.",
            "category": "FACTUAL_EXTRACTION",
        },
    ).json()
    q2 = client.post(
        f"/api/v1/evaluation/datasets/{ds_id}/questions",
        json={
            "question": "What is the candidate's salary?",
            "reference_answer": None,
            "category": "UNANSWERABLE",
        },
    ).json()

    def fake_rag(db, sid, question):
        return rag_service.RagAnswer(
            answer=f"Answer for: {question} [Source: Page 1]",
            sources=[
                rag_service.RagSource(
                    document_id=doc.id,
                    chunk_id=chunk.id,
                    chunk_index=0,
                    page_number=1,
                    score=0.82,
                    section="PROJECTS",
                    section_heading="PROJECTS",
                )
            ],
            retrieval_decision=rag_service.RetrievalDecision.SIMILARITY_PASSED,
            grounding_score=1.0,
            answer_quality=AnswerQualityResult(score=1.0, addresses_intent=True, has_citations=True),
        )

    monkeypatch.setattr(rag_service, "answer_question", fake_rag)

    # Run 1 (baseline)
    def scores_run1(*, question, answer, retrieved_contexts, reference_answer=None):
        if reference_answer is None:
            return RagasSampleScores(
                context_precision=None,
                context_recall=None,
                faithfulness=0.8,
                answer_relevancy=0.7,
                metric_errors={"context_precision": "Skipped: missing reference_answer."},
            )
        return RagasSampleScores(
            context_precision=0.6,
            context_recall=0.5,
            faithfulness=0.8,
            answer_relevancy=0.7,
        )

    monkeypatch.setattr(evaluation_service.ragas_adapter, "evaluate_sample", scores_run1)
    run1_resp = client.post("/api/v1/evaluation/runs", json={"dataset_id": ds_id})
    assert run1_resp.status_code == 201
    run1 = run1_resp.json()
    assert run1["status"] == "COMPLETED"
    assert run1["metrics"]["context_precision"] == 0.6
    assert run1["metrics"]["context_recall"] == 0.5
    assert run1["metrics"]["faithfulness"] == 0.8
    assert run1["metrics"]["answer_relevancy"] == 0.7
    assert len(run1["results"]) == 2
    assert run1["results"][0]["retrieved_contexts"][0]["section"] == "PROJECTS"

    # Run 2 (improved candidate)
    def scores_run2(*, question, answer, retrieved_contexts, reference_answer=None):
        if reference_answer is None:
            return RagasSampleScores(
                context_precision=None,
                context_recall=None,
                faithfulness=1.0,
                answer_relevancy=0.9,
                metric_errors={"context_precision": "Skipped: missing reference_answer."},
            )
        return RagasSampleScores(
            context_precision=0.9,
            context_recall=0.85,
            faithfulness=1.0,
            answer_relevancy=0.9,
        )

    monkeypatch.setattr(evaluation_service.ragas_adapter, "evaluate_sample", scores_run2)
    run2_resp = client.post("/api/v1/evaluation/runs", json={"dataset_id": ds_id})
    assert run2_resp.status_code == 201
    run2 = run2_resp.json()

    # Overview reflects persisted history.
    ov = client.get("/api/v1/evaluation/overview")
    assert ov.status_code == 200
    assert ov.json()["total_runs"] == 2
    assert ov.json()["total_questions_evaluated"] == 4
    assert ov.json()["succeeded_evaluations"] == 4
    assert ov.json()["failed_evaluations"] == 0

    # Comparison computes exact deltas.
    cmp_resp = client.get(
        f"/api/v1/evaluation/runs/compare?baseline_run_id={run1['id']}&candidate_run_id={run2['id']}"
    )
    assert cmp_resp.status_code == 200
    deltas = cmp_resp.json()["metric_deltas"]
    assert deltas["context_precision"] == 0.3
    assert deltas["context_recall"] == 0.35
    assert deltas["faithfulness"] == 0.2
    assert deltas["answer_relevancy"] == 0.2

    # Export JSON & CSV include all 4 metrics separately (no composite substitute).
    exp_json = client.get(f"/api/v1/evaluation/runs/{run2['id']}/export?format=json")
    assert exp_json.status_code == 200
    body = exp_json.json()
    assert set(body["average_metrics"].keys()) == {
        "context_precision",
        "context_recall",
        "faithfulness",
        "answer_relevancy",
    }
    assert len(body["per_question_results"]) == 2
    assert len(body["failed_or_partial_cases"]) == 1  # q2 missing reference note

    exp_csv = client.get(f"/api/v1/evaluation/runs/{run2['id']}/export?format=csv")
    assert exp_csv.status_code == 200
    assert "text/csv" in exp_csv.headers["content-type"]
    assert "context_precision,context_recall,faithfulness,answer_relevancy" in exp_csv.text

    # Sanity check IDs preserved.
    assert {r["question_id"] for r in run2["results"]} == {q1["id"], q2["id"]}


def test_run_stops_on_rate_limit_and_records_partial(client, db_session, monkeypatch):
    session, _, _ = _seed_session_chunk(db_session)
    ds = client.post(
        "/api/v1/evaluation/datasets",
        json={"name": "Rate Limit Stop", "session_id": str(session.id)},
    ).json()
    for i in range(3):
        client.post(
            f"/api/v1/evaluation/datasets/{ds['id']}/questions",
            json={"question": f"Question {i}", "category": "TECHNICAL"},
        )

    calls = {"count": 0}

    def fake_rag_429(db, sid, question):
        calls["count"] += 1
        raise LLMError("HTTP 429 RESOURCE_EXHAUSTED")

    monkeypatch.setattr(rag_service, "answer_question", fake_rag_429)

    resp = client.post(
        "/api/v1/evaluation/runs",
        json={"dataset_id": ds["id"], "stop_on_rate_limit": True},
    )
    assert resp.status_code == 201
    data = resp.json()
    assert calls["count"] == 1
    assert data["status"] == "FAILED"
    assert [r["status"] for r in data["results"]] == ["FAILED", "SKIPPED", "SKIPPED"]
    assert "429" in (data["error_message"] or "")
