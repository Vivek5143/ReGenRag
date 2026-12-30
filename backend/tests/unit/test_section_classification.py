"""Regression tests for document-aware section classification,
experience/projects extraction, section-preserving context construction,
and citation preservation (zero paid API calls).
"""

from __future__ import annotations

import uuid

from app.api.schemas import QuerySource
from app.db.enums import DocumentStatus
from app.db.models.document import Document
from app.db.models.document_chunk import DocumentChunk
from app.evaluation import answer_quality, grounding as grounding_module
from app.generation import prompt
from app.ingestion import chunker
from app.ingestion.loader import LoadedPage
from app.ingestion.sections import SectionCategory, split_into_sections
from app.retrieval import context_builder, llm_grader, query_intent, vector_store
from app.retrieval.vector_store import RetrievedChunk
from app.services import rag_service, session_service


def _chunk(
    page: int | None,
    text: str,
    index: int = 0,
    *,
    score: float = 0.85,
    section: str | None = None,
    section_heading: str | None = None,
) -> RetrievedChunk:
    meta = None
    if section is not None or section_heading is not None:
        meta = {}
        if section is not None:
            meta["section"] = section
        if section_heading is not None:
            meta["section_heading"] = section_heading
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        chunk_index=index,
        page_number=page,
        content=text,
        score=score,
        metadata=meta,
    )


def _with_processed_document(db_session):
    session = session_service.create_session(db_session)
    db_session.add(
        Document(
            id=uuid.uuid4(),
            session_id=session.id,
            filename="resume.pdf",
            stored_filename="resume.pdf",
            content_type="application/pdf",
            file_size=10,
            storage_path=f"{session.id}/resume.pdf",
            status=DocumentStatus.PROCESSED,
        )
    )
    db_session.commit()
    return session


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


# 1. Resume with employment and projects
def test_resume_employment_and_projects_stay_separate():
    text = (
        "WORK EXPERIENCE\n"
        "Acme Corp — Software Engineer\n"
        "Jan 2022 – Present\n"
        "- Built FastAPI microservices.\n\n"
        "PROJECTS\n"
        "AtlasAI\n"
        "- Personal RAG assistant using Python and pgvector.\n"
        "TransactAI\n"
        "- Independent fraud detection project."
    )
    chunks = chunker.chunk_pages(
        [LoadedPage(page_number=1, text=text, metadata={"source": "resume.pdf"})],
        document_id=uuid.uuid4(),
        filename="resume.pdf",
        chunk_size=1000,
        chunk_overlap=100,
    )
    assert len(chunks) == 2
    assert chunks[0].metadata["section"] == SectionCategory.PROFESSIONAL_EXPERIENCE.value
    assert chunks[0].metadata["section_heading"] == "WORK EXPERIENCE"
    assert "Acme Corp" in chunks[0].content
    assert "AtlasAI" not in chunks[0].content

    assert chunks[1].metadata["section"] == SectionCategory.PROJECTS.value
    assert chunks[1].metadata["section_heading"] == "PROJECTS"
    assert "AtlasAI" in chunks[1].content
    assert "TransactAI" in chunks[1].content


# 2. Resume with internship and projects
def test_resume_internship_and_projects_stay_separate():
    text = (
        "EXPERIENCE\n"
        "Beta Labs — Software Engineer Intern\n"
        "May 2024 – Jul 2024\n"
        "- Built evaluation scripts.\n\n"
        "TECHNICAL PROJECTS\n"
        "AtlasAI — Built a RAG pipeline."
    )
    spans = split_into_sections(text)
    assert [s.section for s in spans] == [
        SectionCategory.INTERNSHIP,
        SectionCategory.PROJECTS,
    ]


# 3. Freelance work versus full-time employment
def test_freelance_vs_full_time_employment():
    text = (
        "PROFESSIONAL EXPERIENCE\n"
        "NovaTech — Backend Engineer (2023–Present)\n\n"
        "FREELANCE EXPERIENCE\n"
        "Independent client work — Built API integrations (2022)."
    )
    spans = split_into_sections(text)
    assert [s.section for s in spans] == [
        SectionCategory.PROFESSIONAL_EXPERIENCE,
        SectionCategory.FREELANCE,
    ]


# 4. Virtual internships listed under certifications remain CERTIFICATIONS
def test_virtual_internship_under_certifications_not_employment():
    text = (
        "CERTIFICATIONS\n"
        "Forage Virtual Internship\n"
        "JPMorgan Chase Software Engineering Job Simulation (2024)\n"
        "AWS Certified Cloud Practitioner\n\n"
        "PROJECTS\n"
        "AtlasAI — Personal project."
    )
    spans = split_into_sections(text)
    assert len(spans) == 2
    assert spans[0].section is SectionCategory.CERTIFICATIONS
    assert spans[0].heading == "CERTIFICATIONS"
    assert "Virtual Internship" in spans[0].text
    assert spans[1].section is SectionCategory.PROJECTS


# 5. Resume with projects only (no employment)
def test_resume_projects_only_has_no_employment_section():
    text = (
        "EDUCATION\n"
        "B.Tech Computer Science, 2025\n\n"
        "PROJECTS\n"
        "AtlasAI — Personal RAG system (2024)\n"
        "TransactAI — Academic fraud model (2024)\n\n"
        "TECHNICAL SKILLS\n"
        "Python, FastAPI, PostgreSQL"
    )
    chunks = chunker.chunk_pages(
        [LoadedPage(page_number=1, text=text, metadata={"source": "resume.pdf"})],
        document_id=uuid.uuid4(),
        filename="resume.pdf",
        chunk_size=1000,
        chunk_overlap=100,
    )
    sections = [c.metadata["section"] for c in chunks]
    assert SectionCategory.PROFESSIONAL_EXPERIENCE.value not in sections
    assert SectionCategory.INTERNSHIP.value not in sections
    assert SectionCategory.PROJECTS.value in sections


# 6. Multiple employers and internships stay distinct across page break
def test_multiple_employers_internships_and_cross_page_section():
    page1 = (
        "WORK EXPERIENCE\n"
        "Alpha Inc — Senior Engineer (2022–2024)\n"
        "- Led platform team."
    )
    page2 = (
        "Beta Corp — Software Engineer (2020–2022)\n"
        "- Built distributed APIs.\n\n"
        "INTERNSHIPS\n"
        "Gamma Labs — ML Intern (Summer 2019)\n"
        "Delta Systems — Backend Intern (Summer 2018)"
    )
    chunks = chunker.chunk_pages(
        [
            LoadedPage(page_number=1, text=page1, metadata={"source": "resume.pdf"}),
            LoadedPage(page_number=2, text=page2, metadata={"source": "resume.pdf"}),
        ],
        document_id=uuid.uuid4(),
        filename="resume.pdf",
        chunk_size=1000,
        chunk_overlap=100,
    )
    assert [(c.page_number, c.metadata["section"]) for c in chunks] == [
        (1, SectionCategory.PROFESSIONAL_EXPERIENCE.value),
        (2, SectionCategory.PROFESSIONAL_EXPERIENCE.value),
        (2, SectionCategory.INTERNSHIP.value),
    ]


# 7. Question asking for total professional experience
def test_total_professional_experience_intent_and_prompt_rules():
    q = "How many years of professional experience does he have?"
    intent = query_intent.classify_intent(q)
    assert intent is query_intent.QueryIntent.EXPERIENCE

    p = prompt.build_baseline_prompt(q, "[Section: PROJECTS]\n[Source: Page 1]\nAtlasAI", intent=intent)
    assert "Do NOT calculate total professional experience by adding project durations" in p
    assert "### Professional Experience Summary" in p
    assert "ONLY" in p
    assert "Do not invent" in p


# 8. Question asking for AI-related professional experience
def test_ai_experience_and_project_questions_intents():
    assert (
        query_intent.classify_intent("Does his resume mention AI Engineer experience?")
        is query_intent.QueryIntent.EXPERIENCE
    )
    assert (
        query_intent.classify_intent("What technologies has he used professionally?")
        is query_intent.QueryIntent.EXPERIENCE
    )
    assert (
        query_intent.classify_intent("Which companies has he worked for?")
        is query_intent.QueryIntent.EXPERIENCE
    )
    assert (
        query_intent.classify_intent("What projects has he developed?")
        is query_intent.QueryIntent.PROJECTS
    )
    # Existing intent invariants remain intact.
    assert (
        query_intent.classify_intent("Does the candidate have Kubernetes experience?")
        is query_intent.QueryIntent.FACT_VERIFICATION
    )
    assert (
        query_intent.classify_intent("Tell me about this PDF. Is he suitable for an AI Engineer role?")
        is query_intent.QueryIntent.EVALUATION
    )


# 9. Ambiguous overall experience question separates categories via rag_service
def test_ambiguous_experience_question_groups_sections_and_guides_prompt(db_session, monkeypatch):
    session = _with_processed_document(db_session)
    question = "What experience does this candidate have?"

    proj_chunk = _chunk(
        2,
        "AtlasAI — Built a RAG chatbot.\nTransactAI — Fraud classifier.",
        index=1,
        score=0.91,
        section=SectionCategory.PROJECTS.value,
        section_heading="PROJECTS",
    )
    cert_chunk = _chunk(
        2,
        "Forage Virtual Internship Certificate",
        index=2,
        score=0.82,
        section=SectionCategory.CERTIFICATIONS.value,
        section_heading="CERTIFICATIONS",
    )
    exp_chunk = _chunk(
        1,
        "Acme Corp — Backend Developer (Jan 2023 – Dec 2023)",
        index=0,
        score=0.79,
        section=SectionCategory.PROFESSIONAL_EXPERIENCE.value,
        section_heading="WORK EXPERIENCE",
    )
    chunks = [proj_chunk, cert_chunk, exp_chunk]

    captured: dict = {}

    monkeypatch.setattr(rag_service.retriever, "retrieve_with_sections", lambda *a, **k: chunks)
    monkeypatch.setattr(rag_service.llm_grader, "grade_relevance", lambda q, cs, **_: _all_relevant(cs))
    monkeypatch.setattr(
        rag_service.grounding,
        "grade_grounding",
        lambda q, ctx, ans, **_: grounding_module.GroundingResult(score=1.0, reason="grounded"),
    )

    def fake_generate(q, ctx, **kwargs):
        captured["context"] = ctx
        captured["intent"] = kwargs.get("intent")
        captured["section_aware"] = kwargs.get("section_aware")
        return (
            "### Professional Experience\n"
            "- Acme Corp — Backend Developer (Jan 2023 – Dec 2023) [Source: Page 1]\n\n"
            "### Technical Projects\n"
            "- AtlasAI and TransactAI (listed under Projects, not employment) [Source: Page 2]\n\n"
            "### Certifications\n"
            "- Forage Virtual Internship Certificate [Source: Page 2]\n\n"
            "### Professional Experience Summary\n"
            "- Verified professional employment: 12 months (Jan 2023 – Dec 2023). Projects excluded."
        )

    monkeypatch.setattr(rag_service.generator, "generate_answer", fake_generate)

    result = rag_service.answer_question(db_session, session.id, question)
    assert result.query_intent is query_intent.QueryIntent.EXPERIENCE
    assert captured["intent"] is query_intent.QueryIntent.EXPERIENCE
    assert captured["section_aware"] is True

    ctx = captured["context"]
    exp_pos = ctx.index('[Section: PROFESSIONAL_EXPERIENCE | Heading: "WORK EXPERIENCE"]')
    proj_pos = ctx.index('[Section: PROJECTS | Heading: "PROJECTS"]')
    cert_pos = ctx.index('[Section: CERTIFICATIONS | Heading: "CERTIFICATIONS"]')
    assert exp_pos < proj_pos < cert_pos

    assert result.answer_quality is not None
    assert result.answer_quality.addresses_intent is True
    assert result.answer_quality.has_citations is True
    assert result.answer_quality.score == 1.0


# 10. Missing or ambiguous employment dates
def test_missing_employment_dates_answer_quality_and_unknown_prose():
    # Body prose mentioning keywords alone must NOT create fake sections.
    prose = "This candidate worked on an internship project and earned a certificate."
    spans = split_into_sections(prose)
    assert len(spans) == 1
    assert spans[0].section is SectionCategory.UNKNOWN

    quality = answer_quality.evaluate_answer_quality(
        "How many years of professional experience does he have?",
        (
            "### Professional Experience\n"
            "- Acme Corp — Software Engineer (dates not provided) [Source: Page 1]\n\n"
            "### Professional Experience Summary\n"
            "- Total duration cannot be calculated because employment dates are missing."
        ),
        query_intent.QueryIntent.EXPERIENCE,
    )
    assert quality.addresses_intent is True
    assert quality.has_citations is True
    assert quality.score == 1.0


# 11. Chunks retrieved from different sections are never merged into one section
def test_context_builder_keeps_sections_distinct_and_backward_compatible():
    c_proj = _chunk(
        2,
        "AtlasAI RAG app",
        index=1,
        section=SectionCategory.PROJECTS.value,
        section_heading="PROJECTS",
    )
    c_exp_1 = _chunk(
        1,
        "Acme Corp part 1",
        index=0,
        section=SectionCategory.PROFESSIONAL_EXPERIENCE.value,
        section_heading="WORK EXPERIENCE",
    )
    c_exp_2 = _chunk(
        1,
        "Acme Corp part 2",
        index=2,
        section=SectionCategory.PROFESSIONAL_EXPERIENCE.value,
        section_heading="WORK EXPERIENCE",
    )

    # Default behavior unchanged (no section headers).
    default_ctx = context_builder.build_context([c_proj, c_exp_1])
    assert "[Section:" not in default_ctx
    assert default_ctx == "[Source: Page 2]\nAtlasAI RAG app\n\n[Source: Page 1]\nAcme Corp part 1"

    # Grouped mode synthesizes chunks within each section without merging sections.
    grouped_ctx = context_builder.build_context(
        [c_proj, c_exp_1, c_exp_2],
        group_by_section=True,
    )
    assert grouped_ctx.count("[Section: PROFESSIONAL_EXPERIENCE") == 1
    assert grouped_ctx.count("[Section: PROJECTS") == 1
    assert grouped_ctx.index("Acme Corp part 1") < grouped_ctx.index("Acme Corp part 2")
    assert grouped_ctx.index("Acme Corp part 2") < grouped_ctx.index('[Section: PROJECTS | Heading: "PROJECTS"]')


# 12. Page citations & section metadata round-trip through vector_store and QuerySource
def test_vector_store_and_source_schema_preserve_section_and_page(db_session):
    session = _with_processed_document(db_session)
    doc = db_session.query(Document).filter(Document.session_id == session.id).one()

    vec = [1.0] + [0.0] * 383
    db_session.add(
        DocumentChunk(
            id=uuid.uuid4(),
            document_id=doc.id,
            chunk_index=3,
            content="AtlasAI — built with pgvector",
            page_number=2,
            meta={
                "source": "resume.pdf",
                "section": SectionCategory.PROJECTS.value,
                "section_heading": "PROJECTS",
            },
            embedding=vec,
        )
    )
    db_session.commit()

    hits = vector_store.similarity_search(db_session, vec, session_id=session.id, top_k=5)
    assert len(hits) == 1
    assert hits[0].page_number == 2
    assert hits[0].section == SectionCategory.PROJECTS.value
    assert hits[0].section_heading == "PROJECTS"

    source = QuerySource(
        document_id=hits[0].document_id,
        chunk_id=hits[0].chunk_id,
        chunk_index=hits[0].chunk_index,
        page_number=hits[0].page_number,
        score=hits[0].score,
        section=hits[0].section,
        section_heading=hits[0].section_heading,
    )
    assert source.page_number == 2
    assert source.section == "PROJECTS"
    assert source.section_heading == "PROJECTS"
