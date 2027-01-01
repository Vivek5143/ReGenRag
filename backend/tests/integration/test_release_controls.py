"""Production authentication, record ownership, and asynchronous evaluations."""

import secrets
from pathlib import Path
from uuid import UUID

import pytest
from fastapi.testclient import TestClient

from app.core.config import settings
from app.db.enums import DocumentStatus, EvaluationRunStatus
from app.db.models.document import Document
from app.db.models.document_chunk import DocumentChunk
from app.db.models.evaluation import EvaluationRun
from app.evaluation.ragas_adapter import RagasSampleScores
from app.services import evaluation_service, rag_service


API = "/api/v1"
EVAL = API + "/evaluation"
HEADER = {"X-ReGenRAG": "1"}


def test_example_files_have_no_credentials():
    root = Path(__file__).resolve().parents[3]
    for path in ("backend/.env.example", "frontend/.env.example", "deploy/compose.env.example"):
        for line in (root / path).read_text(encoding="utf-8").splitlines():
            name, _, value = line.partition("=")
            if name.strip().endswith(("_KEY", "_TOKEN", "_SECRET", "_PASSWORD", "APP_USERS")):
                if value.strip():
                    pytest.fail(f"Clear {name.strip()} in {path} before release.", pytrace=False)


def test_production_rejects_unsafe_defaults(monkeypatch):
    from app.main import create_app

    monkeypatch.setattr(settings, "app_env", "production")
    monkeypatch.setattr(settings, "app_users", "")
    with pytest.raises(RuntimeError, match="APP_USERS"):
        create_app()


@pytest.fixture
def accounts(client, monkeypatch):
    from app.core.auth import password_record
    from app.core.middleware import reset_rate_limiter

    reset_rate_limiter()

    password = secrets.token_urlsafe(20)
    monkeypatch.setattr(settings, "app_users", ",".join(
        password_record(name, password) for name in ("alice", "bob")
    ))
    with TestClient(client.app, base_url="https://testserver", headers=HEADER) as browser:
        yield browser, password


def login(browser, name, password):
    reply = browser.post(API + "/auth/login", json={"username": name, "password": password})
    assert reply.status_code == 200
    assert all(flag in reply.headers["set-cookie"].lower()
               for flag in ("__host-", "httponly", "secure", "samesite=strict"))
    assert reply.json()["username"] == name


def test_unconfigured_development_does_not_prompt_for_login(client):
    assert client.get(API + "/auth/session").json() == {"required": False, "username": None}


def test_auth_required_csrf_and_logout(accounts):
    browser, password = accounts
    signed_out = {"required": True, "username": None}
    assert browser.get(API + "/auth/session").json() == signed_out
    assert browser.get(EVAL + "/overview").status_code == 401
    assert browser.post(API + "/sessions").status_code == 401
    assert browser.get("/health").status_code == 200
    assert browser.post(API + "/auth/login", json={
        "username": "alice", "password": "wrong",
    }).status_code == 401
    login(browser, "alice", password)
    assert browser.get(API + "/auth/session").json() == {"required": True, "username": "alice"}
    assert browser.post(API + "/sessions", headers={"X-ReGenRAG": ""}).status_code == 403
    cookie = browser.headers.copy()
    cookie["cookie"] = "; ".join(f"{k}={v}" for k, v in browser.cookies.items())
    assert browser.post(API + "/auth/logout").status_code == 204
    assert browser.get(API + "/auth/session").json() == signed_out
    assert browser.get(EVAL + "/overview", headers=cookie).status_code == 401


def seed(browser, db):
    sid = browser.post(API + "/sessions").json()["session_id"]
    doc = Document(session_id=UUID(sid), filename="fixture.pdf", stored_filename="file.pdf",
                   content_type="application/pdf", file_size=10, storage_path=f"{sid}/file.pdf",
                   status=DocumentStatus.PROCESSED)
    db.add(doc)
    db.flush()
    db.add(DocumentChunk(document_id=doc.id, chunk_index=0, page_number=1,
                         content="Fixture", meta={}, embedding=[1.0] + [0.0] * 383))
    db.commit()
    data = {"session_id": sid, "document_id": str(doc.id)}
    dataset = browser.post(EVAL + "/datasets", json={"name": "Private", **data}).json()
    q = browser.post(EVAL + f"/datasets/{dataset['id']}/questions", json={
        "question": "Example question?", "reference_answer": "Answer", **data,
    }).json()
    return sid, dataset["id"], q["id"]


def fake_pipeline(monkeypatch):
    monkeypatch.setattr(rag_service, "answer_question",
                        lambda *_: rag_service.RagAnswer(answer="Answer", sources=[]))
    monkeypatch.setattr(evaluation_service.ragas_adapter, "evaluate_sample",
                        lambda **_: RagasSampleScores(1, 1, 1, 1))


def test_accounts_isolate_documents_history_and_mutations(accounts, db_session, monkeypatch):
    browser, password = accounts
    fake_pipeline(monkeypatch)
    login(browser, "alice", password)
    sid, did, qid = seed(browser, db_session)
    run = browser.post(EVAL + "/runs", json={"dataset_id": did}).json()
    rid = run["id"]
    assert len(browser.get(EVAL + "/documents").json()) == 1
    assert browser.get(EVAL + "/overview").json()["total_runs"] == 1
    browser.post(API + "/auth/logout")
    login(browser, "bob", password)
    for path in ("/datasets", "/runs", "/documents"):
        assert browser.get(EVAL + path).json() == []
    overview = browser.get(EVAL + "/overview").json()
    assert overview["total_runs"] == overview["total_questions_evaluated"] == 0
    assert browser.get(API + f"/sessions/{sid}").status_code == 404
    assert browser.delete(API + f"/sessions/{sid}").status_code == 404
    assert browser.get(API + f"/sessions/{sid}/documents").status_code == 404
    assert browser.get(EVAL + f"/runs/{rid}/export").status_code == 404
    assert browser.post(EVAL + f"/runs/{rid}/resume").status_code == 404
    assert browser.post(EVAL + "/runs", json={"dataset_id": did}).status_code == 404
    assert browser.delete(EVAL + f"/questions/{qid}").status_code == 404
    assert browser.delete(EVAL + f"/datasets/{did}").status_code == 404
    _, own, _ = seed(browser, db_session)
    assert browser.post(EVAL + "/runs", json={"dataset_id": own, "session_id": sid}).status_code == 400


def test_background_run_and_retry(client, db_session, monkeypatch):
    _, did, _ = seed(client, db_session)
    fake_pipeline(monkeypatch)
    monkeypatch.setattr(evaluation_service.ragas_adapter, "evaluate_sample",
                        lambda **_: RagasSampleScores(1, 1, 1, None, {"answer_relevancy": "timeout"}))
    reply = client.post(EVAL + "/runs?background=true", json={"dataset_id": did})
    assert reply.status_code == 202 and reply.json()["status"] == "RUNNING"
    path = EVAL + "/runs/" + reply.json()["id"]
    assert client.get(path).json()["status"] == "PARTIAL"
    fake_pipeline(monkeypatch)
    assert client.post(path + "/resume?background=true").status_code == 202
    assert client.get(path).json()["status"] == "COMPLETED"


def test_background_preflight_and_interruption(client, db_session, monkeypatch):
    sid, did, _ = seed(client, db_session)
    fake_pipeline(monkeypatch)
    run = client.post(EVAL + "/runs?background=true", json={"dataset_id": did}).json()
    saved = db_session.query(EvaluationRun).one()
    saved.status = EvaluationRunStatus.RUNNING
    saved.background_job = True
    db_session.commit()
    recovered = client.get(EVAL + "/runs/" + run["id"]).json()
    assert recovered["status"] != "RUNNING"
    assert recovered["results"][0]["generated_answer"] == "Answer"
    client.delete(API + "/sessions/" + sid)
    assert client.post(EVAL + "/runs?background=true", json={"dataset_id": did}).status_code == 400
    assert db_session.query(EvaluationRun).count() == 1


def test_worker_capacity_and_recovery_do_not_repeat_answers(client, db_session, monkeypatch):
    _, did, _ = seed(client, db_session)
    jobs = []
    fake_pipeline(monkeypatch)
    first = evaluation_service.execute_evaluation_run(
        db_session, dataset_id=UUID(did), schedule=jobs.append,
    )
    path = EVAL + "/runs/" + str(first.id)
    try:
        assert client.get(path).json()["status"] == "RUNNING"
        assert client.post(path + "/resume?background=true").status_code == 400
        assert client.post(EVAL + "/runs?background=true", json={"dataset_id": did}).status_code == 409
        assert db_session.query(EvaluationRun).count() == 1
    finally:
        jobs.pop()()
    assert client.get(path).json()["status"] == "COMPLETED"


def test_worker_failure_is_retryable(client, db_session, monkeypatch):
    _, did, _ = seed(client, db_session)
    fake_pipeline(monkeypatch)
    with monkeypatch.context() as patch:
        def interrupted(*args, **kwargs):
            raise RuntimeError("private failure detail")
        patch.setattr(evaluation_service, "_evaluate_pending_results", interrupted)
        reply = client.post(EVAL + "/runs?background=true", json={"dataset_id": did})
    path = EVAL + "/runs/" + reply.json()["id"]
    run = client.get(path).json()
    assert run["can_resume"] and "interrupted" in run["error_message"]
    assert "private failure detail" not in str(run)
    client.post(path + "/resume?background=true")
    assert client.get(path).json()["status"] == "COMPLETED"


def test_background_jobs_are_scoped_to_the_signed_in_user(accounts, db_session, monkeypatch):
    browser, password = accounts
    login(browser, "alice", password)
    _, did, _ = seed(browser, db_session)
    fake_pipeline(monkeypatch)
    reply = browser.post(EVAL + "/runs?background=true", json={"dataset_id": did})
    path = EVAL + "/runs/" + reply.json()["id"]
    assert browser.get(path).json()["status"] == "COMPLETED"
    login(browser, "bob", password)
    assert browser.get(path).status_code == 404


def test_invalid_login_never_reflects_the_password(accounts):
    browser, password = accounts
    reply = browser.post(API + "/auth/login", json={"username": "", "password": password})
    assert reply.status_code == 422 and password not in reply.text
