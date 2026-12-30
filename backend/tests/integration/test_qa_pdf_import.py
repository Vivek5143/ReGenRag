"""Tests for deterministic Q&A PDF import (zero LLM calls).

Verifies exact reference-answer preservation, malformed/missing entry flagging,
editing/review/approval gating, RAGAS evaluation using user-supplied references,
and removal of AI generation endpoints.
"""

from __future__ import annotations

import io
import uuid

from reportlab.pdfgen import canvas

from app.db.enums import DocumentStatus, QuestionReviewStatus
from app.db.models.document import Document
from app.db.models.document_chunk import DocumentChunk
from app.evaluation.ragas_adapter import RagasSampleScores
from app.generation import llm as llm_module
from app.services import evaluation_service, rag_service, session_service


def _make_pdf_bytes(pages: list[str]) -> bytes:
    buf = io.BytesIO()
    c = canvas.Canvas(buf)
    for text in pages:
        y = 760
        for line in text.split("\n"):
            c.drawString(60, y, line)
            y -= 16
        c.showPage()
    c.save()
    return buf.getvalue()


def _seed_target_doc(db):
    session = session_service.create_session(db)
    doc = Document(
        id=uuid.uuid4(),
        session_id=session.id,
        filename="target_polity.pdf",
        stored_filename=f"{uuid.uuid4()}.pdf",
        content_type="application/pdf",
        file_size=100,
        storage_path=f"{session.id}/target_polity.pdf",
        status=DocumentStatus.PROCESSED,
    )
    db.add(doc)
    db.commit()
    chunk = DocumentChunk(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=0,
        page_number=14,
        content="Article 32 grants the right to constitutional remedies.",
        meta={"section": "OTHER"},
        embedding=[1.0] + [0.0] * 383,
    )
    db.add(chunk)
    db.commit()
    return session, doc, chunk


def test_import_qa_pdf_preserves_reference_verbatim_with_zero_llm_calls(
    client, db_session, monkeypatch
):
    # Guarantee no LLM call is ever attempted during import.
    monkeypatch.setattr(
        llm_module,
        "get_llm_client",
        lambda: (_ for _ in ()).throw(AssertionError("LLM must not be called on Q&A PDF import")),
    )

    session, doc, chunk = _seed_target_doc(db_session)
    pdf_bytes = _make_pdf_bytes(
        [
            "Q1: What is the significance of Article 32?\n"
            "Category: Conceptual\n"
            "Pages: 14\n"
            "Reference Answer: Article 32 grants the right to constitutional remedies\n"
            "and allows individuals to approach the Supreme Court.\n"
            "Q2: What does Article 51A cover?\n"
            "Q3: How many schedules are in the Constitution?\n"
            "A3: 12 schedules."
        ]
    )

    resp = client.post(
        "/api/v1/evaluation/datasets/import-qa-pdf",
        files={"file": ("polity_qa.pdf", pdf_bytes, "application/pdf")},
        data={
            "name": "My Polity QA",
            "target_session_id": str(session.id),
            "target_document_id": str(doc.id),
        },
    )
    assert resp.status_code == 201
    data = resp.json()
    summary = data["import_summary"]
    assert summary["total_extracted"] == 3
    assert summary["complete_pairs"] == 2
    assert summary["flagged_entries"] == 1

    questions = data["questions"]
    # Q1: exact verbatim multi-line reference answer preserved, explicit page & category kept.
    q1 = questions[0]
    assert q1["question"] == "What is the significance of Article 32?"
    assert q1["reference_answer"] == (
        "Article 32 grants the right to constitutional remedies\n"
        "and allows individuals to approach the Supreme Court."
    )
    assert q1["category"] == "CONCEPTUAL"
    assert q1["source_pages"] == [14]
    assert q1["is_ai_generated"] is False
    assert q1["review_status"] == QuestionReviewStatus.PENDING_REVIEW.value

    # Q2: missing answer is NEVER invented — flagged as NEEDS_CORRECTION.
    q2 = questions[1]
    assert "Article 51A" in q2["question"]
    assert q2["reference_answer"] is None
    assert q2["review_status"] == QuestionReviewStatus.NEEDS_CORRECTION.value
    assert "missing reference answer" in (q2["reviewer_notes"] or "").lower()

    # Q3: complete pair with short answer preserved verbatim.
    q3 = questions[2]
    assert q3["reference_answer"] == "12 schedules."
    assert q3["review_status"] == QuestionReviewStatus.PENDING_REVIEW.value

    # Edit Q2 manually and approve Q1 only; run RAGAS evaluation against Q1's exact reference.
    edited = client.post(
        f"/api/v1/evaluation/questions/{q2['id']}/review",
        json={
            "review_status": "REJECTED",
            "reviewer_notes": "Skipping for now.",
        },
    )
    assert edited.status_code == 200

    approved = client.post(
        f"/api/v1/evaluation/questions/{q1['id']}/review",
        json={"review_status": "APPROVED"},
    )
    assert approved.status_code == 200

    captured_refs: list[str | None] = []

    def fake_rag(db, sid, question):
        return rag_service.RagAnswer(
            answer="Article 32 allows remedies in the Supreme Court [Source: Page 14].",
            sources=[
                rag_service.RagSource(
                    document_id=doc.id, chunk_id=chunk.id, chunk_index=0, page_number=14, score=0.9
                )
            ],
        )

    def fake_ragas(*, question, answer, retrieved_contexts, reference_answer=None):
        captured_refs.append(reference_answer)
        return RagasSampleScores(
            context_precision=0.9, context_recall=0.85, faithfulness=1.0, answer_relevancy=0.92
        )

    monkeypatch.setattr(rag_service, "answer_question", fake_rag)
    monkeypatch.setattr(evaluation_service.ragas_adapter, "evaluate_sample", fake_ragas)

    run = client.post("/api/v1/evaluation/runs", json={"dataset_id": data["id"]})
    assert run.status_code == 201
    assert run.json()["total_questions"] == 1
    assert captured_refs == [q1["reference_answer"]]


def test_ai_generation_endpoints_removed(client):
    fake_id = str(uuid.uuid4())
    assert client.post(f"/api/v1/evaluation/datasets/{fake_id}/generate", json={}).status_code in (404, 405)
    assert client.post(f"/api/v1/evaluation/questions/{fake_id}/regenerate").status_code in (404, 405)
    assert client.post("/api/v1/evaluation/datasets/import-pdf").status_code in (404, 405)


def test_malformed_pdf_with_no_markers_returns_warning(client):
    pdf_bytes = _make_pdf_bytes(["Just plain prose without any question markers."])
    resp = client.post(
        "/api/v1/evaluation/datasets/import-qa-pdf",
        files={"file": ("plain.pdf", pdf_bytes, "application/pdf")},
    )
    assert resp.status_code == 201
    summary = resp.json()["import_summary"]
    assert summary["total_extracted"] == 0
    assert len(summary["warnings"]) >= 1
