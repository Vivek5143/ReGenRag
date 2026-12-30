"""Regression tests from the post-RAGAS Indian Polity retrieval quality audit.

Covers:
- Document-type-aware section classification (textbooks vs resumes)
- Suppression of lowercase single-word heading false positives
- Metadata persistence and suppression of resume rules on UNKNOWN/OTHER chunks
- Explicit numbered-reference extraction and word-boundary term retrieval
- Cross-session isolation for term-augmented retrieval
- Intent routing for 'contribute differently' and 'on what date'
- Prompt rules for historical vs current facts, exact dates, conciseness, and abstention

All tests run locally with mocked LLMs (zero Gemini API calls).
"""

from __future__ import annotations

import uuid

from app.db.enums import DocumentStatus
from app.db.models.document import Document
from app.db.models.document_chunk import DocumentChunk
from app.evaluation import grounding as grounding_module
from app.generation import prompt
from app.ingestion import chunker
from app.ingestion.loader import LoadedPage
from app.ingestion.sections import (
    MEANINGFUL_SECTION_VALUES,
    SectionCategory,
    is_heading_candidate,
    is_resume_like_document,
    split_into_sections,
)
from app.retrieval import llm_grader, query_intent, retriever, vector_store
from app.retrieval.vector_store import RetrievedChunk
from app.services import rag_service, session_service

DIM = 384


def _vec(*leading: float) -> list[float]:
    out = [0.0] * DIM
    for i, val in enumerate(leading):
        out[i] = float(val)
    return out


def _seed_doc(db, session, filename="indian_polity.pdf", status=DocumentStatus.PROCESSED):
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


def _seed_chunk(db, doc, idx, page, content, vector, *, section="UNKNOWN", heading=None):
    meta = {"source": doc.filename, "section": section}
    if heading is not None:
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


def _all_relevant(chunks: list[RetrievedChunk]) -> llm_grader.LlmRetrievalGrading:
    return llm_grader.LlmRetrievalGrading(
        judgements=[
            llm_grader.ChunkRelevance(chunk_id=c.chunk_id, relevant=True, reason="ok")
            for c in chunks
        ],
        relevant_count=len(chunks),
        failed_count=0,
        has_relevant_evidence=bool(chunks),
        reason=f"{len(chunks)} of {len(chunks)} chunks judged relevant",
    )


# 1. Lowercase single-word prose tokens never become section headings
def test_lowercase_single_words_rejected_as_headings():
    for word in ("employment", "qualifications", "language", "activities", "education", "experience"):
        assert is_heading_candidate(word) is False

    # Properly cased headings remain valid candidates when resume mode is on.
    assert is_heading_candidate("WORK EXPERIENCE") is True
    assert is_heading_candidate("Education") is True
    assert is_heading_candidate("PROJECTS") is True


# 2. Textbook-like PDFs stay UNKNOWN instead of getting resume categories
def test_textbook_pages_do_not_get_resume_sections():
    pages = [
        LoadedPage(
            page_number=i + 1,
            text=(
                "Constitution of India\n"
                "Education\n"
                "The Constituent Assembly met on December 9, 1946.\n"
                "employment\n"
                "The Preamble declares India a sovereign republic.\n"
                "qualifications\n"
                "Fundamental Rights are enshrined in Part III.\n"
                "activities\n"
                "Directive Principles guide state policy."
            ),
            metadata={"source": "indian_polity.pdf"},
        )
        for i in range(12)
    ]
    assert is_resume_like_document([p.text for p in pages]) is False

    chunks = chunker.chunk_pages(
        pages,
        document_id=uuid.uuid4(),
        filename="indian_polity.pdf",
        chunk_size=1000,
        chunk_overlap=100,
    )
    assert chunks
    assert all(c.metadata["section"] == SectionCategory.UNKNOWN.value for c in chunks)
    assert all("section_heading" not in c.metadata for c in chunks)


def test_short_textbook_excerpt_with_single_generic_heading_not_resume():
    pages = [
        "Chapter 1: Historical Background\nEducation\nNotes on colonial policy.",
        "Chapter 2: Making of the Constitution\nemployment\nDiscussion of public services.",
    ]
    assert is_resume_like_document(pages) is False

    spans = split_into_sections(pages[0], allow_resume_sections=False)
    assert len(spans) == 1
    assert spans[0].section is SectionCategory.UNKNOWN
    assert spans[0].heading is None


def test_resume_like_document_still_detected():
    multi_section = [
        "VIVEK DALVI\nWORK EXPERIENCE\nAcme Corp — Engineer\nPROJECTS\nReGenRAG — RAG app"
    ]
    assert is_resume_like_document(multi_section) is True

    single_multi_word = [
        "Jane Doe\nPROFESSIONAL EXPERIENCE\nAcme Corp — Backend Developer (2022–2024)"
    ]
    assert is_resume_like_document(single_multi_word) is True


# 3. UNKNOWN / OTHER textbook chunks persist cleanly and do not inject resume rules
def test_unknown_section_chunks_do_not_inject_resume_rules_in_rag_service(db_session, monkeypatch):
    session = session_service.create_session(db_session)
    doc = _seed_doc(db_session, session, "indian_polity.pdf")
    c = _seed_chunk(
        db_session,
        doc,
        0,
        125,
        "A republic has an elected head of State, unlike a hereditary monarchy.",
        _vec(1.0),
        section=SectionCategory.UNKNOWN.value,
    )

    stored = vector_store.similarity_search(db_session, _vec(1.0), session_id=session.id, top_k=5)
    assert len(stored) == 1
    assert stored[0].section == "UNKNOWN"
    assert stored[0].section not in MEANINGFUL_SECTION_VALUES

    captured: dict = {}
    monkeypatch.setattr(rag_service.retriever, "retrieve", lambda *a, **k: stored)
    monkeypatch.setattr(rag_service.llm_grader, "grade_relevance", lambda q, cs, **_: _all_relevant(cs))
    monkeypatch.setattr(
        rag_service.grounding,
        "grade_grounding",
        lambda q, ctx, ans, **_: grounding_module.GroundingResult(score=1.0, reason="ok"),
    )

    def fake_generate(q, ctx, **kwargs):
        captured["ctx"] = ctx
        captured["section_aware"] = kwargs.get("section_aware", False)
        return "India is a republic because the head of State is elected [Source: Page 125]."

    monkeypatch.setattr(rag_service.generator, "generate_answer", fake_generate)

    result = rag_service.answer_question(
        db_session, session.id, "Explain what republic means in the Constitution."
    )
    assert result.answer
    assert captured["section_aware"] is False
    assert "[Section:" not in captured["ctx"]
    assert "[Source: Page 125]" in captured["ctx"]
    assert c.id == stored[0].chunk_id


# 4. Reference-term extraction & word-boundary term-augmented retrieval
def test_extract_reference_terms():
    assert query_intent.extract_reference_terms(
        "Explain how Article 32 and Article 226 both protect rights."
    ) == ("Article 32", "Article 226")
    assert query_intent.extract_reference_terms(
        "Compare article 32 with Article 32 and Section 14A."
    ) == ("article 32", "Section 14A")
    assert query_intent.extract_reference_terms(
        "What actual work experience does this candidate have?"
    ) == ()


def test_fetch_by_terms_word_boundary_and_session_isolation(db_session):
    session_a = session_service.create_session(db_session)
    session_b = session_service.create_session(db_session)
    doc_a = _seed_doc(db_session, session_a, "polity_a.pdf")
    doc_b = _seed_doc(db_session, session_b, "polity_b.pdf")

    c_32 = _seed_chunk(
        db_session, doc_a, 0, 218, "Article 32 guarantees the right to constitutional remedies.", _vec(0.95, 0.05)
    )
    c_226 = _seed_chunk(
        db_session,
        doc_a,
        1,
        220,
        "The Supreme Court (Article 32) and high courts (Article 226) can issue writs.",
        _vec(0.4, 0.6),
    )
    c_other = _seed_chunk(
        db_session, doc_b, 0, 220, "Article 226 secret in another session.", _vec(1.0, 0.0)
    )

    hits = vector_store.fetch_by_terms(
        db_session,
        session_id=session_a.id,
        terms=("Article 3", "Article 226"),
        query_embedding=_vec(1.0, 0.0),
        limit_per_term=2,
    )
    # Word boundary: "Article 3" must NOT match "Article 32".
    assert hits["Article 3"] == []
    # Session isolation: session_b chunk must NOT be returned.
    assert [h.chunk_id for h in hits["Article 226"]] == [c_226.id]
    assert c_other.id not in [h.chunk_id for h in hits["Article 226"]]
    assert c_32.id not in [h.chunk_id for h in hits["Article 226"]]


def test_retrieve_with_terms_recovers_missing_article_226(db_session, monkeypatch):
    session = session_service.create_session(db_session)
    doc = _seed_doc(db_session, session, "polity.pdf")

    c_32 = _seed_chunk(db_session, doc, 0, 218, "Article 32 protects Fundamental Rights.", _vec(1.0, 0.0))
    _seed_chunk(db_session, doc, 1, 378, "Articles 358 and 359 during emergency.", _vec(0.9, 0.1))
    c_226 = _seed_chunk(
        db_session,
        doc,
        2,
        221,
        "Under Article 226, high courts can issue writs for Fundamental Rights and ordinary legal rights.",
        _vec(0.2, 0.8),
    )

    monkeypatch.setattr(retriever, "embed_query", lambda q: _vec(1.0, 0.0))
    hits = retriever.retrieve_with_terms(
        db_session,
        session.id,
        "Explain how Article 32 and Article 226 both protect rights.",
        top_k=2,
        terms=("Article 32", "Article 226"),
        max_combined=5,
    )
    ids = [h.chunk_id for h in hits]
    # Original dense top-2 preserved first, missing Article 226 appended cleanly.
    assert ids[0] == c_32.id
    assert c_226.id in ids
    assert len(ids) == len(set(ids)) == 3


def test_rag_service_uses_term_retrieval_for_article_comparison(db_session, monkeypatch):
    session = session_service.create_session(db_session)
    doc = _seed_doc(db_session, session, "polity.pdf")
    c_32 = RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=0,
        page_number=218,
        content="Article 32 protects Fundamental Rights in the Supreme Court.",
        score=0.72,
        metadata={"section": "UNKNOWN"},
    )
    c_226 = RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=doc.id,
        chunk_index=1,
        page_number=221,
        content="Article 226 empowers high courts to issue writs for legal and Fundamental Rights.",
        score=0.58,
        metadata={"section": "UNKNOWN"},
    )

    called = {"terms": None}

    def fake_retrieve_with_terms(db, sid, q, *, top_k=None, terms=(), max_combined=None):
        called["terms"] = terms
        return [c_32, c_226]

    monkeypatch.setattr(rag_service.retriever, "retrieve_with_terms", fake_retrieve_with_terms)
    monkeypatch.setattr(rag_service.llm_grader, "grade_relevance", lambda q, cs, **_: _all_relevant(cs))
    monkeypatch.setattr(
        rag_service.grounding,
        "grade_grounding",
        lambda q, ctx, ans, **_: grounding_module.GroundingResult(score=1.0, reason="ok"),
    )
    monkeypatch.setattr(
        rag_service.generator,
        "generate_answer",
        lambda q, ctx, **_: (
            "Article 32 (Supreme Court) covers only Fundamental Rights [Source: Page 218]; "
            "Article 226 (high courts) also covers ordinary legal rights [Source: Page 221]."
        ),
    )

    res = rag_service.answer_question(
        db_session,
        session.id,
        "Explain how Article 32 and Article 226 both protect rights, and identify their important difference.",
    )
    assert called["terms"] == ("Article 32", "Article 226")
    assert res.query_intent is query_intent.QueryIntent.COMPARISON
    assert "Article 226" in res.answer


# 5. Intent routing fixes for Example B (adoption date) and Example D (FR vs DPSP)
def test_intent_routing_for_date_and_difference_questions():
    assert (
        query_intent.classify_intent("On what date was the Constitution of India adopted?")
        is query_intent.QueryIntent.EXTRACTION
    )
    assert (
        query_intent.classify_intent(
            "How do Fundamental Rights and Directive Principles contribute differently to the constitutional vision of justice?"
        )
        is query_intent.QueryIntent.COMPARISON
    )


# 6. Prompt guidance covers historical vs current, exact dates, conciseness, abstention
def test_prompt_reconciles_historical_vs_current_and_date_distinction():
    text = prompt.build_baseline_prompt(
        "How many categories of Fundamental Rights are described in the book?",
        "[Source: Page 181]\nOriginally seven...\n\n[Source: Page 182]\n44th Amendment deleted right to property; now six.",
        intent=query_intent.QueryIntent.EXTRACTION,
    )
    assert "historical and amended/current" in text
    assert "exact question directly first" in text
    assert "enforcement/commencement date instead of an adoption date" in text
    assert "not available" in text.lower()
    assert "ONLY" in text

    # Baseline invariance preserved for GENERAL intent.
    assert prompt.build_baseline_prompt("q", "ctx") == prompt.build_baseline_prompt(
        "q", "ctx", intent=query_intent.QueryIntent.GENERAL
    )
