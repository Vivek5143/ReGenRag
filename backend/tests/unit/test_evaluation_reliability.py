"""Mocked tests for RAGAS evaluation HTTP 429 pacing, bounded retries,
accurate counters, partial persistence, and idempotent resume.
"""

from __future__ import annotations

import threading
import time
import uuid
from datetime import timedelta

import pytest
from sqlalchemy.orm import Session as DbSession

from app.core.exceptions import LLMError, SessionNotActiveError
from app.db.enums import DocumentStatus, SessionStatus
from app.db.models.evaluation import EvaluationResult, EvaluationRun
from app.db.models.session import utcnow
from app.db.models.document import Document
from app.db.models.document_chunk import DocumentChunk
from app.evaluation.ragas_adapter import RagasSampleScores
from app.evaluation.rate_limit import (
    RateLimitedLLMClient,
    compute_backoff_delay,
    parse_retry_delay_seconds,
)
from app.services import cleanup_service, evaluation_service, rag_service, session_service


def _seed_doc(db):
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
        content="Article 32 grants constitutional remedies.",
        meta={"section": "OTHER"},
        embedding=[1.0] + [0.0] * 383,
    )
    db.add(chunk)
    db.commit()
    return session, doc, chunk


class _FakeClock:
    def __init__(self):
        self.now = 0.0
        self.sleeps: list[float] = []

    def time(self) -> float:
        return self.now

    def sleep(self, seconds: float) -> None:
        self.sleeps.append(seconds)
        self.now += seconds


class _ScriptedLLM:
    def __init__(self, outcomes):
        self.outcomes = list(outcomes)
        self.calls = 0

    def complete(self, prompt: str, *, max_tokens: int = 512) -> str:
        self.calls += 1
        item = self.outcomes.pop(0)
        if isinstance(item, Exception):
            raise item
        return item


def test_parse_retry_delay_and_backoff_computation():
    assert parse_retry_delay_seconds("Please retry in 27.4s.") == pytest.approx(27.4)
    assert parse_retry_delay_seconds("ignored", retry_after_header="12") == 12.0
    assert parse_retry_delay_seconds("no delay here") is None

    # Provider hint respected (+0.5s safety margin) and capped.
    assert compute_backoff_delay(0, base_delay=5.0, max_delay=60.0, retry_hint=27.0) == 27.5
    assert compute_backoff_delay(0, base_delay=5.0, max_delay=20.0, retry_hint=45.0) == 20.0

    # Exponential backoff with deterministic jitter when no hint is provided.
    assert compute_backoff_delay(0, base_delay=5.0, max_delay=60.0, jitter_fn=lambda s: 0.5) == 5.5
    assert compute_backoff_delay(1, base_delay=5.0, max_delay=60.0, jitter_fn=lambda s: 0.5) == 10.5
    assert compute_backoff_delay(5, base_delay=5.0, max_delay=30.0, jitter_fn=lambda s: 0.0) == 30.0


def test_rate_limited_llm_paces_and_succeeds_after_429_retry():
    clock = _FakeClock()
    inner = _ScriptedLLM(
        [
            "first ok",
            LLMError("HTTP 429 RESOURCE_EXHAUSTED. Please retry in 10.0s."),
            "recovered ok",
        ]
    )
    client = RateLimitedLLMClient(
        inner,
        min_interval_seconds=4.5,
        max_retries=2,
        base_delay_seconds=5.0,
        max_delay_seconds=60.0,
        sleep_fn=clock.sleep,
        clock_fn=clock.time,
        jitter_fn=lambda _: 0.0,
    )

    assert client.complete("p1") == "first ok"
    assert client.complete("p2") == "recovered ok"
    assert inner.calls == 3
    assert client.rate_limit_retries == 1
    assert client.rate_limit_errors == 1
    # First sleep is pacing (4.5s); second sleep is provider retry hint (10.5s).
    assert clock.sleeps == [pytest.approx(4.5), pytest.approx(10.5)]


def test_rate_limited_llm_exhausts_bounded_retries():
    clock = _FakeClock()
    inner = _ScriptedLLM(
        [
            LLMError("HTTP 429 RESOURCE_EXHAUSTED"),
            LLMError("HTTP 429 RESOURCE_EXHAUSTED"),
            LLMError("HTTP 429 RESOURCE_EXHAUSTED"),
        ]
    )
    client = RateLimitedLLMClient(
        inner,
        min_interval_seconds=0.0,
        max_retries=2,
        base_delay_seconds=2.0,
        max_delay_seconds=60.0,
        sleep_fn=clock.sleep,
        clock_fn=clock.time,
        jitter_fn=lambda _: 0.0,
    )
    with pytest.raises(LLMError, match="429"):
        client.complete("always limited")
    assert inner.calls == 3
    assert client.rate_limit_retries == 2
    assert client.rate_limit_errors == 3
    assert clock.sleeps == [2.0, 4.0]


def test_partial_run_counters_and_idempotent_resume(client, db_session, monkeypatch):
    session, doc, chunk = _seed_doc(db_session)
    ds = client.post(
        "/api/v1/evaluation/datasets",
        json={"name": "Resume Reliability", "session_id": str(session.id)},
    ).json()

    for i in range(4):
        client.post(
            f"/api/v1/evaluation/datasets/{ds['id']}/questions",
            json={
                "question": f"Q{i + 1}: What does Article 32 say?",
                "reference_answer": "Article 32 grants constitutional remedies.",
                "category": "FACTUAL_EXTRACTION",
            },
        )

    rag_calls: list[str] = []

    def fake_rag_first_pass(db, sid, question):
        rag_calls.append(question)
        if question.startswith("Q2"):
            raise LLMError("HTTP 429 RESOURCE_EXHAUSTED. Please retry in 27s.")
        return rag_service.RagAnswer(
            answer=f"Answer for {question}",
            sources=[
                rag_service.RagSource(
                    document_id=doc.id, chunk_id=chunk.id, chunk_index=0, page_number=1, score=0.9
                )
            ],
        )

    monkeypatch.setattr(rag_service, "answer_question", fake_rag_first_pass)
    monkeypatch.setattr(
        evaluation_service.ragas_adapter,
        "evaluate_sample",
        lambda **_: RagasSampleScores(
            context_precision=0.8, context_recall=0.7, faithfulness=0.9, answer_relevancy=0.85
        ),
    )

    # First pass: Q1 succeeds, Q2 hits 429 (FAILED), Q3 & Q4 are SKIPPED.
    r1 = client.post(
        "/api/v1/evaluation/runs",
        json={"dataset_id": ds["id"], "stop_on_rate_limit": True},
    )
    assert r1.status_code == 201
    run = r1.json()
    run_id = run["id"]
    assert run["status"] == "PARTIAL"
    assert run["total_questions"] == 4
    assert run["processed_questions"] == 2  # SKIPPED never counted as processed!
    assert run["succeeded_questions"] == 1
    assert run["failed_questions"] == 1
    assert run["skipped_questions"] == 2
    assert run["pending_questions"] == 0
    assert run["rate_limited"] is True
    assert run["can_resume"] is True
    assert [x["status"] for x in run["results"]] == ["COMPLETED", "FAILED", "SKIPPED", "SKIPPED"]

    # Remember Q1 result row ID so we verify it is untouched on resume.
    q1_result_id = run["results"][0]["id"]
    rag_calls.clear()

    # Resume: now provider succeeds for Q2, Q3, Q4. Q1 MUST NOT be rerun!
    def fake_rag_resume(db, sid, question):
        rag_calls.append(question)
        return rag_service.RagAnswer(
            answer=f"Resumed answer for {question}",
            sources=[
                rag_service.RagSource(
                    document_id=doc.id, chunk_id=chunk.id, chunk_index=0, page_number=1, score=0.9
                )
            ],
        )

    monkeypatch.setattr(rag_service, "answer_question", fake_rag_resume)
    monkeypatch.setattr(
        evaluation_service.ragas_adapter,
        "evaluate_sample",
        lambda **_: RagasSampleScores(
            context_precision=1.0, context_recall=0.9, faithfulness=1.0, answer_relevancy=0.95
        ),
    )

    r2 = client.post(f"/api/v1/evaluation/runs/{run_id}/resume", json={"stop_on_rate_limit": True})
    assert r2.status_code == 200
    resumed = r2.json()

    # Q1 was NOT rerun and no duplicate rows were created!
    assert len(rag_calls) == 3
    assert all(not q.startswith("Q1") for q in rag_calls)
    assert len(resumed["results"]) == 4
    assert resumed["results"][0]["id"] == q1_result_id
    assert resumed["results"][0]["context_precision"] == 0.8  # preserved verbatim!

    assert resumed["status"] == "COMPLETED"
    assert resumed["total_questions"] == 4
    assert resumed["processed_questions"] == 4
    assert resumed["succeeded_questions"] == 4
    assert resumed["failed_questions"] == 0
    assert resumed["skipped_questions"] == 0
    assert resumed["pending_questions"] == 0
    assert resumed["can_resume"] is False
    # Recomputed average across Q1 (0.8) + Q2..Q4 (1.0) = 0.95
    assert resumed["metrics"]["context_precision"] == 0.95

    # Resuming an already completed run is rejected cleanly.
    again = client.post(f"/api/v1/evaluation/runs/{run_id}/resume")
    assert again.status_code == 400


def test_resume_one_question_and_fill_only_missing_scores(client, db_session, monkeypatch) -> None:
    session, doc, chunk = _seed_doc(db_session)
    base = "/api/v1/evaluation"
    dataset = client.post(f"{base}/datasets", json={
        "name": "Individual retries", "session_id": str(session.id),
    }).json()
    for name in ("success", "failed", "partial"):
        client.post(f"{base}/datasets/{dataset['id']}/questions",
                    json={"question": name, "reference_answer": "example", "category": "TECHNICAL"})
    calls: list[str] = []
    metrics: list[str] = []

    def answer(db, sid, question: str) -> rag_service.RagAnswer:
        calls.append(question)
        if question == "failed" and calls.count("failed") == 1:
            raise LLMError("HTTP 503")
        return rag_service.RagAnswer(answer="saved", sources=[
            rag_service.RagSource(document_id=doc.id, chunk_id=chunk.id, chunk_index=0,
                                  page_number=1, score=0.9)
        ])

    def score(name, metric, sample, timeout) -> tuple[float | None, str | None]:
        metrics.append(name)
        if sample.user_input == "partial" and name == "answer_relevancy" and len(calls) == 3:
            return None, "HTTP 429"
        return (0.75 if len(calls) <= 3 else 1.0), None

    from app.generation import llm
    monkeypatch.setattr(llm, "_client", _ScriptedLLM([]))
    monkeypatch.setattr(rag_service, "answer_question", answer)
    monkeypatch.setattr(evaluation_service.ragas_adapter, "_score_single_metric", score)
    run = client.post(f"{base}/runs", json={"dataset_id": dataset["id"],
                                           "stop_on_rate_limit": False}).json()
    rows = {row["question"]: row for row in run["results"]}
    resume = f"{base}/runs/{run['id']}/resume"
    assert client.post(resume, json={"question_ids": [rows["success"]["question_id"]]}).status_code == 400
    assert client.post(resume, json={"question_ids": [str(uuid.uuid4())]}).status_code == 400
    retried = client.post(resume, json={"question_ids": [rows["failed"]["question_id"]]}).json()
    assert len(calls) == 4 and calls[-1] == "failed"
    assert retried["can_resume"] and retried["status"] == "PARTIAL"
    # Scores can still be recovered from the stored snapshot after cleanup.
    session_service.close_session(db_session, session.id)
    cleanup_service.cleanup_session(db_session, session.id)
    metrics.clear()
    complete = client.post(resume, json={"question_ids": [rows["partial"]["question_id"]]}).json()
    assert complete["status"] == "COMPLETED" and not complete["can_resume"]
    assert len(calls) == 4 and metrics == ["answer_relevancy"]
    final = {row["question"]: row for row in complete["results"]}
    assert final["success"] == rows["success"]
    assert final["partial"]["faithfulness"] == 0.75
    assert final["partial"]["answer_relevancy"] == 1.0
    assert final["partial"]["metric_errors"] is None
    assert final["failed"]["id"] == rows["failed"]["id"]
    db_session.refresh(session)
    assert session.status == SessionStatus.CLOSED


def _benchmark(db, session, doc, count: int = 2):
    dataset = evaluation_service.create_dataset(
        db, name="Session lifecycle", session_id=session.id, document_id=doc.id,
    )
    for number in range(count):
        evaluation_service.add_question(
            db, dataset_id=dataset.id, question=f"Question {number}", reference_answer="Reference",
            session_id=session.id, document_id=doc.id,
        )
    return dataset


def _successful_scores(**kwargs) -> RagasSampleScores:
    return RagasSampleScores(0.8, 0.7, 0.9, 0.85)


@pytest.mark.parametrize("problem", ["expired", "past_due", "closed", "missing", "unprocessed",
                                     "unindexed", "wrong_session", "removed"])
def test_invalid_target_fails_before_run_creation(
    client, db_session, monkeypatch, problem: str,
) -> None:
    session, doc, chunk = _seed_doc(db_session)
    dataset = _benchmark(db_session, session, doc)
    payload = {"dataset_id": str(dataset.id)}
    if problem == "expired":
        session.status = SessionStatus.EXPIRED
    elif problem == "past_due":
        session.expires_at = utcnow() - timedelta(seconds=1)
    elif problem == "closed":
        session.status = SessionStatus.CLOSED
    elif problem == "missing":
        payload["session_id"] = str(uuid.uuid4())
    elif problem == "unprocessed":
        doc.status = DocumentStatus.UPLOADED
    elif problem == "unindexed":
        db_session.delete(chunk)
    elif problem == "removed":
        db_session.delete(doc)
    else:
        _, other_doc, _ = _seed_doc(db_session)
        payload["document_id"] = str(other_doc.id)
    db_session.commit()
    monkeypatch.setattr(rag_service, "answer_question", lambda *_: pytest.fail("RAG called"))
    response = client.post("/api/v1/evaluation/runs", json=payload)
    assert response.status_code == 400
    assert "PDF" in response.json()["error"]["message"]
    assert db_session.query(EvaluationRun).count() == db_session.query(EvaluationResult).count() == 0
    if problem not in ("missing", "wrong_session"):
        assert str(doc.id) not in {d["document_id"] for d in client.get("/api/v1/evaluation/documents").json()}


def test_twenty_imported_questions_use_replacement_without_mutating_dataset(
    client, db_session, monkeypatch,
) -> None:
    old, old_doc, _ = _seed_doc(db_session)
    dataset = _benchmark(db_session, old, old_doc, count=20)
    old.expires_at = utcnow() - timedelta(seconds=1)
    db_session.commit()
    cleanup_service.cleanup_expired_sessions(db_session)
    new, new_doc, _ = _seed_doc(db_session)
    seen = []

    def answer(db, sid, question: str) -> rag_service.RagAnswer:
        seen.append(sid)
        return rag_service.RagAnswer(answer="Example", sources=[])

    monkeypatch.setattr(rag_service, "answer_question", answer)
    monkeypatch.setattr(evaluation_service.ragas_adapter, "evaluate_sample", _successful_scores)
    response = client.post("/api/v1/evaluation/runs", json={
        "dataset_id": str(dataset.id), "session_id": str(new.id), "document_id": str(new_doc.id),
    })
    assert response.status_code == 201
    run = response.json()
    assert run["succeeded_questions"] == 20 and seen == [new.id] * 20
    assert run["session_id"] == str(new.id) and run["document_id"] == str(new_doc.id)
    db_session.expire_all()
    assert dataset.session_id == old.id
    assert all(q.session_id == old.id and q.document_id == old_doc.id for q in dataset.questions)


def test_session_loss_stops_run_and_resume_revalidates(client, db_session, monkeypatch) -> None:
    session, doc, _ = _seed_doc(db_session)
    dataset = _benchmark(db_session, session, doc, count=4)
    seen = []

    def answer(db, sid, question: str) -> rag_service.RagAnswer:
        seen.append(sid)
        if len(seen) == 2:
            session_service.close_session(db, sid)
            raise SessionNotActiveError("closed during evaluation")
        return rag_service.RagAnswer(answer="Example", sources=[])

    monkeypatch.setattr(rag_service, "answer_question", answer)
    monkeypatch.setattr(evaluation_service.ragas_adapter, "evaluate_sample", _successful_scores)
    run = client.post("/api/v1/evaluation/runs", json={"dataset_id": str(dataset.id)}).json()
    by_question = {row["question"]: row for row in run["results"]}
    assert {key: row["status"] for key, row in by_question.items()} == {
        "Question 0": "COMPLETED", "Question 1": "FAILED",
        "Question 2": "SKIPPED", "Question 3": "SKIPPED",
    }
    assert seen == [session.id] * 2 and "PDF" in run["error_message"]
    url = f"/api/v1/evaluation/runs/{run['id']}"
    assert client.post(url + "/resume").status_code == 400
    assert {row["question"]: row for row in client.get(url).json()["results"]} == by_question
    new, new_doc, _ = _seed_doc(db_session)
    assert client.post(url + "/resume", json={
        "session_id": str(new.id), "document_id": str(doc.id),
    }).status_code == 400
    resumed = client.post(url + "/resume", json={"session_id": str(new.id)}).json()
    assert resumed["status"] == "COMPLETED"
    assert resumed["document_id"] == str(new_doc.id)
    assert by_question["Question 0"] in resumed["results"]
    assert seen[2:] == [new.id] * 3


def test_heartbeat_survives_long_metric_then_stops(client, db_session, monkeypatch) -> None:
    session, doc, _ = _seed_doc(db_session)
    dataset = _benchmark(db_session, session, doc)
    idle, _, _ = _seed_doc(db_session)
    start = utcnow()
    now = [start]
    monkeypatch.setattr(session_service, "_now", lambda: now[0])
    monkeypatch.setattr(session_service, "_HEARTBEAT_MAX_SECONDS", 0.02)
    monkeypatch.setattr(rag_service, "answer_question",
                        lambda *_: rag_service.RagAnswer(answer="saved", sources=[]))

    def slow_score(**kwargs) -> RagasSampleScores:
        if now[0] == start:
            now[0] = start + timedelta(minutes=45)
            deadline = time.monotonic() + 3
            while time.monotonic() < deadline:
                db_session.refresh(session)
                if session.last_activity >= now[0]:
                    break
                time.sleep(0.01)
            assert session.last_activity >= now[0]
            now[0] = start + timedelta(minutes=65)
            cleanup_service.cleanup_expired_sessions(db_session, now=now[0])
            db_session.refresh(idle)
            assert idle.status == SessionStatus.EXPIRED
        return _successful_scores()

    monkeypatch.setattr(evaluation_service.ragas_adapter, "evaluate_sample", slow_score)
    run = client.post("/api/v1/evaluation/runs", json={"dataset_id": str(dataset.id)}).json()
    assert run["succeeded_questions"] == 2
    db_session.refresh(session)
    assert session.status == SessionStatus.ACTIVE
    assert not any(t.name == "evaluation-session-heartbeat" for t in threading.enumerate())
    cleanup_service.cleanup_expired_sessions(db_session, now=now[0] + timedelta(minutes=61))
    db_session.refresh(session)
    assert session.status == SessionStatus.EXPIRED


def test_suspended_evaluation_survives_cleanup_before_next_heartbeat(db_session, monkeypatch) -> None:
    active, doc, _ = _seed_doc(db_session)
    idle, _, _ = _seed_doc(db_session)
    now = utcnow()
    monkeypatch.setattr(session_service, "_now", lambda: now)
    # Simulate a sleeping machine. No heartbeat ran during the clock jump,
    # and a different worker performs the first cleanup on wake.
    with session_service.evaluation_activity(db_session, {active.id}):
        now += timedelta(hours=2)
        with DbSession(bind=db_session.get_bind()) as sweeper:
            cleanup_service.cleanup_expired_sessions(sweeper)
        db_session.expire_all()
        assert idle.status == SessionStatus.EXPIRED
        assert session_service.get_active_session(db_session, active.id).id == active.id
        assert db_session.get(Document, doc.id) is not None
        db_session.commit()
    db_session.refresh(active)
    assert active.last_activity == now
    cleanup_service.cleanup_expired_sessions(db_session, now=now + timedelta(minutes=61))
    db_session.refresh(active)
    assert active.status == SessionStatus.EXPIRED


def test_evaluation_exception_releases_expiry_protection(db_session, monkeypatch) -> None:
    session, _, _ = _seed_doc(db_session)
    now = utcnow()
    monkeypatch.setattr(session_service, "_now", lambda: now)
    with pytest.raises(RuntimeError, match="worker stopped"):
        with session_service.evaluation_activity(db_session, {session.id}):
            raise RuntimeError("worker stopped")
    now += timedelta(hours=2)
    with pytest.raises(SessionNotActiveError):
        session_service.get_active_session(db_session, session.id)
    db_session.rollback()
    assert session_service.expire_sessions(db_session) == 1
    assert not any(t.name == "evaluation-session-heartbeat" for t in threading.enumerate())


def test_foreign_evidence_is_never_scored_or_saved(client, db_session, monkeypatch) -> None:
    session, doc, _ = _seed_doc(db_session)
    dataset = _benchmark(db_session, session, doc)
    _, other, foreign = _seed_doc(db_session)
    source = rag_service.RagSource(
        document_id=other.id, chunk_id=foreign.id, chunk_index=0, page_number=1, score=0.9,
    )
    monkeypatch.setattr(rag_service, "answer_question",
                        lambda *_: rag_service.RagAnswer(answer="Wrong source", sources=[source]))
    monkeypatch.setattr(evaluation_service.ragas_adapter, "evaluate_sample",
                        lambda **_: pytest.fail("Foreign evidence reached RAGAS"))
    run = client.post("/api/v1/evaluation/runs", json={"dataset_id": str(dataset.id)}).json()
    assert run["failed_questions"] == run["skipped_questions"] == 1
    assert all(not row["generated_answer"] and not row["retrieved_contexts"] for row in run["results"])


def test_heartbeat_never_revives_closed_or_past_due_sessions(db_session, monkeypatch) -> None:
    closed, _, _ = _seed_doc(db_session)
    past_due, _, _ = _seed_doc(db_session)
    control, _, _ = _seed_doc(db_session)
    session_service.close_session(db_session, closed.id)
    past_due.expires_at = utcnow() - timedelta(minutes=1)
    db_session.commit()
    before = closed.expires_at, past_due.expires_at, control.expires_at
    monkeypatch.setattr(session_service, "_HEARTBEAT_MAX_SECONDS", 0.02)
    with session_service.evaluation_activity(db_session, {closed.id, past_due.id, control.id}):
        deadline = time.monotonic() + 3
        while time.monotonic() < deadline:
            db_session.refresh(control)
            if control.expires_at > before[2]:
                break
            time.sleep(0.01)
        assert control.expires_at > before[2]
    db_session.refresh(closed)
    db_session.refresh(past_due)
    assert closed.status == SessionStatus.CLOSED and closed.expires_at == before[0]
    assert past_due.expires_at == before[1]


def test_invalid_second_question_rejects_whole_run_before_first_call(
    db_session, client, monkeypatch,
) -> None:
    active, doc, _ = _seed_doc(db_session)
    inactive, other, _ = _seed_doc(db_session)
    dataset = _benchmark(db_session, active, doc, count=1)
    evaluation_service.add_question(
        db_session, dataset_id=dataset.id, question="Stale target", session_id=inactive.id,
        document_id=other.id,
    )
    session_service.close_session(db_session, inactive.id)
    monkeypatch.setattr(rag_service, "answer_question", lambda *_: pytest.fail("RAG called"))
    reply = client.post("/api/v1/evaluation/runs", json={"dataset_id": str(dataset.id)})
    assert reply.status_code == 400
    assert db_session.query(EvaluationRun).count() == 0


def test_legacy_run_with_mismatched_document_recovers_with_explicit_target(
    client, db_session, monkeypatch,
) -> None:
    original, document, _ = _seed_doc(db_session)
    dataset = _benchmark(db_session, original, document, count=1)
    replacement, new_document, _ = _seed_doc(db_session)
    session_service.close_session(db_session, original.id)

    def fail(db, sid, question: str) -> rag_service.RagAnswer:
        raise SessionNotActiveError("lost")

    monkeypatch.setattr(rag_service, "answer_question", fail)
    run = evaluation_service.execute_evaluation_run(
        db_session, dataset_id=dataset.id, session_id=replacement.id,
    )
    # Reproduce a pre-fix run that paired a fresh session with the old PDF.
    run.document_id = document.id
    db_session.commit()
    url = f"/api/v1/evaluation/runs/{run.id}/resume"
    assert client.post(url).status_code == 400
    seen = []

    def answer(db, sid, question: str) -> rag_service.RagAnswer:
        seen.append(sid)
        return rag_service.RagAnswer(answer="Example", sources=[])

    monkeypatch.setattr(rag_service, "answer_question", answer)
    monkeypatch.setattr(evaluation_service.ragas_adapter, "evaluate_sample", _successful_scores)
    retry = client.post(url, json={
        "session_id": str(replacement.id), "document_id": str(new_document.id),
    })
    assert retry.status_code == 200 and retry.json()["status"] == "COMPLETED"
    assert retry.json()["document_id"] == str(new_document.id) and seen == [replacement.id]
