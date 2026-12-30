"""Regression tests for Phase 4 retrieval recall, chunk boundary integrity,
batched LLM relevance grading, HTTP 429 handling, and completeness checks.
"""

from __future__ import annotations

import json
import uuid

import httpx
import pytest

from app.core.exceptions import LLMError
from app.db.enums import DocumentStatus
from app.db.models.document import Document
from app.db.models.document_chunk import DocumentChunk
from app.evaluation import answer_quality, grounding as grounding_module
from app.generation import llm, prompt
from app.ingestion import chunker
from app.ingestion.loader import LoadedPage
from app.ingestion.sections import SectionCategory
from app.retrieval import llm_grader, query_intent, relevance_prompt, retriever, vector_store
from app.retrieval.vector_store import RetrievedChunk
from app.services import rag_service, session_service

DIM = 384


def _vec(*leading: float) -> list[float]:
    out = [0.0] * DIM
    for i, val in enumerate(leading):
        out[i] = float(val)
    return out


def _seed_doc(db, session, filename="resume.pdf", status=DocumentStatus.PROCESSED):
    doc = Document(
        id=uuid.uuid4(),
        session_id=session.id,
        filename=filename,
        stored_filename=f"{uuid.uuid4()}.pdf",
        content_type="application/pdf",
        file_size=10,
        storage_path=f"{session.id}/{filename}",
        status=status,
    )
    db.add(doc)
    db.commit()
    return doc


def _seed_chunk(db, doc, idx, page, content, section, vector, heading=None):
    meta = {"source": doc.filename, "section": section}
    if heading:
        meta["section_heading"] = heading
    chunk = DocumentChunk(
        id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=idx,
        page_number=page,
        content=content,
        meta=meta,
        embedding=vector,
    )
    db.add(chunk)
    db.commit()
    return chunk


# 1. EXPERIENCE retrieval includes PROFESSIONAL_EXPERIENCE, INTERNSHIP, FREELANCE
def test_experience_retrieval_includes_all_employment_sections(db_session, monkeypatch):
    session = session_service.create_session(db_session)
    doc = _seed_doc(db_session, session)

    c_prof = _seed_chunk(db_session, doc, 0, 1, "Acme Corp Engineer", "PROFESSIONAL_EXPERIENCE", _vec(0.1, 0.9))
    c_int = _seed_chunk(db_session, doc, 1, 1, "DSW Intern", "INTERNSHIP", _vec(0.1, 0.9))
    c_free = _seed_chunk(db_session, doc, 2, 1, "Freelance Web Dev", "FREELANCE", _vec(0.1, 0.9))
    # High-similarity non-employment chunks that would crowd out top_k=2.
    _seed_chunk(db_session, doc, 3, 1, "Certs 1", "CERTIFICATIONS", _vec(1.0, 0.0))
    _seed_chunk(db_session, doc, 4, 1, "Skills 1", "TECHNICAL_SKILLS", _vec(0.99, 0.01))

    monkeypatch.setattr(retriever, "embed_query", lambda q: _vec(1.0, 0.0))
    sections = query_intent.target_sections_for_intent(
        query_intent.QueryIntent.EXPERIENCE, "What actual work experience does he have?"
    )
    hits = retriever.retrieve_with_sections(
        db_session, session.id, "work experience", top_k=2, sections=sections, max_combined=6
    )
    hit_ids = {h.chunk_id for h in hits}
    assert {c_prof.id, c_int.id, c_free.id}.issubset(hit_ids)


# 2. PROJECTS retrieval includes all project chunks (ReGenRAG, TransactAI, AtlasAI)
def test_projects_retrieval_includes_all_project_chunks(db_session, monkeypatch):
    session = session_service.create_session(db_session)
    doc = _seed_doc(db_session, session)

    p1 = _seed_chunk(db_session, doc, 0, 1, "ReGenRAG RAG app", "PROJECTS", _vec(0.2, 0.8), "PROJECTS")
    p2 = _seed_chunk(db_session, doc, 1, 1, "TransactAI fraud app", "PROJECTS", _vec(0.1, 0.9), "PROJECTS")
    p3 = _seed_chunk(db_session, doc, 2, 1, "AtlasAI platform", "PROJECTS", _vec(0.9, 0.1), "PROJECTS")
    _seed_chunk(db_session, doc, 3, 1, "Header contact", "UNKNOWN", _vec(0.95, 0.05))
    _seed_chunk(db_session, doc, 4, 1, "Education", "EDUCATION", _vec(0.85, 0.15))

    monkeypatch.setattr(retriever, "embed_query", lambda q: _vec(1.0, 0.0))
    hits = retriever.retrieve_with_sections(
        db_session, session.id, "What projects has he developed?", top_k=2, sections=("PROJECTS",), max_combined=6
    )
    hit_ids = {h.chunk_id for h in hits}
    assert {p1.id, p2.id, p3.id}.issubset(hit_ids)


# 3. Cross-session / document isolation
def test_section_retrieval_is_strictly_session_scoped(db_session):
    session_a = session_service.create_session(db_session)
    session_b = session_service.create_session(db_session)
    doc_a = _seed_doc(db_session, session_a, "a.pdf")
    doc_b = _seed_doc(db_session, session_b, "b.pdf")

    ca = _seed_chunk(db_session, doc_a, 0, 1, "Project A", "PROJECTS", _vec(1.0))
    cb = _seed_chunk(db_session, doc_b, 0, 1, "Project B secret", "PROJECTS", _vec(1.0))

    hits = vector_store.fetch_by_sections(
        db_session, session_id=session_a.id, sections=("PROJECTS",), query_embedding=_vec(1.0)
    )
    assert [h.chunk_id for h in hits] == [ca.id]
    assert cb.id not in [h.chunk_id for h in hits]


# 4. Deduplication between semantic and targeted retrieval preserves scores
def test_deduplication_between_semantic_and_targeted_retrieval(db_session, monkeypatch):
    session = session_service.create_session(db_session)
    doc = _seed_doc(db_session, session)
    c1 = _seed_chunk(db_session, doc, 0, 1, "AtlasAI", "PROJECTS", _vec(1.0))
    c2 = _seed_chunk(db_session, doc, 1, 1, "ReGenRAG", "PROJECTS", _vec(0.2, 0.8))

    monkeypatch.setattr(retriever, "embed_query", lambda q: _vec(1.0))
    hits = retriever.retrieve_with_sections(
        db_session, session.id, "projects", top_k=5, sections=("PROJECTS",), max_combined=10
    )
    ids = [h.chunk_id for h in hits]
    assert len(ids) == len(set(ids)) == 2
    by_id = {h.chunk_id: h for h in hits}
    assert by_id[c1.id].score == pytest.approx(1.0, abs=1e-3)
    assert by_id[c2.id].section == "PROJECTS"


# 5. Chunk boundaries prefer entry boundaries & never split words mid-token
def test_chunk_boundaries_preserve_project_names_and_whole_words():
    text = (
        "PROJECTS\n"
        "ReGenRAG — Self-Healing Retrieval-Augmented Generation\n"
        "Technologies: Python, FastAPI, PostgreSQL, pgvector\n"
        "• Built a self-healing pipeline with bounded retries and grounding checks. "
        + ("Added evaluation metrics and retrieval diagnostics. " * 10)
        + "\nTransactAI – Hybrid Transaction Categorization System\n"
        "Technologies: Python, PyTorch, DistilBERT\n"
        "• Combined rules, classifier, and embedding fallback cleanly.\n"
        "AtlasAI – AI-Powered Company Intelligence Platform\n"
        "Technologies: FastAPI, React, TypeScript, ChromaDB\n"
        "• Built AskAtlas assistant with BGE embeddings."
    )
    chunks = chunker.chunk_pages(
        [LoadedPage(page_number=1, text=text, metadata={"source": "resume.pdf"})],
        document_id=uuid.uuid4(),
        filename="resume.pdf",
        chunk_size=550,
        chunk_overlap=80,
    )
    assert len(chunks) >= 2
    # Project names must remain intact inside at least one chunk.
    for name in ("ReGenRAG", "TransactAI", "AtlasAI"):
        assert any(name in c.content for c in chunks)
    # Chunks after the first must not start with lowercase mid-word fragments.
    for c in chunks[1:]:
        first_token = c.content.split()[0]
        assert first_token not in ("re", "dentify", "uilt")


# 6. Page metadata & PROBLEM SOLVING & DSA heading separation
def test_problem_solving_dsa_separated_and_page_metadata_preserved():
    p1 = (
        "TECHNICAL SKILLS\n"
        "Languages — Python, SQL\n\n"
        "PROBLEM SOLVING & DSA\n"
        "• Solved 300+ DSA problems on LeetCode."
    )
    p2 = (
        "PROJECTS\n"
        "AtlasAI — Intelligence Platform\n"
        "• Built search workflows."
    )
    chunks = chunker.chunk_pages(
        [
            LoadedPage(page_number=1, text=p1, metadata={"source": "resume.pdf"}),
            LoadedPage(page_number=2, text=p2, metadata={"source": "resume.pdf"}),
        ],
        document_id=uuid.uuid4(),
        filename="resume.pdf",
        chunk_size=1000,
        chunk_overlap=100,
    )
    assert [(c.page_number, c.metadata["section"]) for c in chunks] == [
        (1, SectionCategory.TECHNICAL_SKILLS.value),
        (1, SectionCategory.ACHIEVEMENTS.value),
        (2, SectionCategory.PROJECTS.value),
    ]


# 7. Batch grading returns one judgement per chunk in ONE LLM call
def test_batch_grading_single_llm_call_for_multiple_chunks():
    chunks = [
        RetrievedChunk(
            chunk_id=uuid.uuid4(), document_id=uuid.uuid4(), chunk_index=i,
            page_number=1, content=f"chunk {i}", score=0.4,
            metadata={"section": sec},
        )
        for i, sec in enumerate(("PROFESSIONAL_EXPERIENCE", "PROJECTS", "CERTIFICATIONS"))
    ]

    class SpyLLM:
        def __init__(self):
            self.calls = 0

        def complete(self, prompt_text, *, max_tokens=512):
            self.calls += 1
            return json.dumps({
                "judgements": [
                    {"chunk_id": str(chunks[0].chunk_id), "relevant": True, "reason": "employment"},
                    {"chunk_id": str(chunks[1].chunk_id), "relevant": False, "reason": "project"},
                    {"chunk_id": str(chunks[2].chunk_id), "relevant": False, "reason": "certification"},
                ],
                "summary": "1 employment chunk relevant",
            })

    spy = SpyLLM()
    grading = llm_grader.grade_relevance(
        "What work experience does he have?",
        chunks,
        client=spy,
        intent=query_intent.QueryIntent.EXPERIENCE,
    )
    assert spy.calls == 1
    assert len(grading.judgements) == 3
    assert grading.relevant_count == 1
    assert grading.failed_count == 0
    assert grading.judgements[0].relevant is True
    assert grading.judgements[1].relevant is False
    assert grading.judgements[2].relevant is False


# 8. Invalid JSON, duplicate IDs, unknown IDs, missing IDs never give false relevance
def test_batch_grading_handles_invalid_duplicate_unknown_and_missing():
    c1 = RetrievedChunk(chunk_id=uuid.uuid4(), document_id=uuid.uuid4(), chunk_index=0, page_number=1, content="a", score=0.3)
    c2 = RetrievedChunk(chunk_id=uuid.uuid4(), document_id=uuid.uuid4(), chunk_index=1, page_number=1, content="b", score=0.3)

    class StaticLLM:
        def __init__(self, raw):
            self.raw = raw

        def complete(self, prompt_text, *, max_tokens=512):
            return self.raw

    # Invalid JSON -> all False, parse_failed=True
    bad = llm_grader.grade_relevance("q", [c1, c2], client=StaticLLM("not json"))
    assert bad.relevant_count == 0
    assert bad.failed_count == 2
    assert bad.has_relevant_evidence is False

    # Duplicate c1 + unknown id + missing c2 -> first c1 kept, unknown ignored, c2 parse_failed=False? No, True & relevant=False
    mixed_raw = json.dumps({
        "judgements": [
            {"chunk_id": str(c1.chunk_id), "relevant": False, "reason": "first"},
            {"chunk_id": str(c1.chunk_id), "relevant": True, "reason": "duplicate ignored"},
            {"chunk_id": str(uuid.uuid4()), "relevant": True, "reason": "unknown ignored"},
        ]
    })
    mixed = llm_grader.grade_relevance("q", [c1, c2], client=StaticLLM(mixed_raw))
    assert len(mixed.judgements) == 2
    assert mixed.relevant_count == 0
    assert mixed.failed_count == 1
    assert mixed.judgements[0].relevant is False
    assert mixed.judgements[1].parse_failed is True


# 9. HTTP 429 fails fast without uncontrolled retries
def test_http_429_does_not_retry_in_gemini_or_rag_service(db_session, monkeypatch):
    calls = {"http": 0}

    def fake_post(*args, **kwargs):
        calls["http"] += 1
        req = httpx.Request("POST", "https://example.test/generateContent")
        return httpx.Response(
            429,
            json={"error": {"status": "RESOURCE_EXHAUSTED", "message": "quota exceeded"}},
            request=req,
        )

    monkeypatch.setattr(llm.httpx, "post", fake_post)
    client = llm.GeminiClient(model="fake", api_key="secret-key", base_url="https://example.test")
    with pytest.raises(LLMError, match="429"):
        client.complete("hello")
    assert calls["http"] == 1

    # Also verify rag_service does not loop on LLMError from grader.
    session = session_service.create_session(db_session)
    doc = _seed_doc(db_session, session)
    _seed_chunk(db_session, doc, 0, 1, "content", "UNKNOWN", _vec(1.0))

    grade_calls = {"count": 0}

    def fail_429(*args, **kwargs):
        grade_calls["count"] += 1
        raise LLMError("HTTP 429 RESOURCE_EXHAUSTED")

    monkeypatch.setattr(rag_service.retriever, "retrieve", lambda *a, **k: [
        RetrievedChunk(chunk_id=uuid.uuid4(), document_id=doc.id, chunk_index=0, page_number=1, content="x", score=0.4)
    ])
    monkeypatch.setattr(rag_service.llm_grader, "grade_relevance", fail_429)
    with pytest.raises(LLMError, match="429"):
        rag_service.answer_question(db_session, session.id, "What is this?")
    assert grade_calls["count"] == 1


# 10 & 11. Tightened relevance prompt rules for EXPERIENCE and PROJECTS
def test_relevance_prompt_separates_experience_certifications_and_projects():
    exp_chunk = RetrievedChunk(
        chunk_id=uuid.uuid4(), document_id=uuid.uuid4(), chunk_index=0,
        page_number=1, content="AWS Virtual Internship", score=0.5,
        metadata={"section": "CERTIFICATIONS"},
    )
    exp_prompt = relevance_prompt.build_batch_relevance_prompt(
        "What professional experience does he have?",
        [exp_chunk],
        intent=query_intent.QueryIntent.EXPERIENCE,
    )
    assert "PROJECTS chunks do NOT establish professional employment" in exp_prompt
    assert "CERTIFICATIONS chunks" in exp_prompt
    assert "TECHNICAL_SKILLS chunks alone do NOT establish professional employment" in exp_prompt

    proj_prompt = relevance_prompt.build_batch_relevance_prompt(
        "What projects has he built?",
        [exp_chunk],
        intent=query_intent.QueryIntent.PROJECTS,
    )
    assert "PROFESSIONAL_EXPERIENCE / employment history chunks should NOT be marked relevant" in proj_prompt


# 12. Incomplete extraction is flagged separately from grounding
def test_incomplete_extraction_is_not_reported_as_exhaustive():
    p = prompt.build_baseline_prompt(
        "List all technologies mentioned in this resume.",
        "[Source: Page 1]\nPython",
        intent=query_intent.QueryIntent.EXTRACTION,
        evidence_incomplete=True,
    )
    assert "incomplete" in p.lower()
    assert "exhaustive" in p.lower()

    aq = answer_quality.evaluate_answer_quality(
        "List all technologies mentioned in this resume.",
        "- Python [Source: Page 1]\n- FastAPI [Source: Page 1]",
        query_intent.QueryIntent.EXTRACTION,
        evidence_incomplete=True,
    )
    assert aq.addresses_intent is False
    assert aq.score < 1.0
    assert any("incomplete" in note.lower() for note in aq.notes)
