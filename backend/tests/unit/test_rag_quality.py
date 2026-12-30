"""Regression tests for query intent, context selection, retrieval decisions,
and answer-quality evaluation (zero live LLM calls).
"""

from __future__ import annotations

import uuid

from app.api.schemas import (
    AnswerQualityResponse,
    QueryResponse,
    QueryRetrievalGrading,
)
from app.db.enums import DocumentStatus
from app.db.models.document import Document
from app.evaluation import answer_quality, grounding as grounding_module
from app.generation import generator, prompt
from app.retrieval import context_builder, llm_grader, query_intent, relevance_prompt
from app.retrieval.vector_store import RetrievedChunk
from app.services import rag_service, session_service


def _chunk(page: int | None, text: str, index: int = 0, *, score: float = 0.4) -> RetrievedChunk:
    return RetrievedChunk(
        chunk_id=uuid.uuid4(),
        document_id=uuid.uuid4(),
        chunk_index=index,
        page_number=page,
        content=text,
        score=score,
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


def _llm_grading_for(chunks: list[RetrievedChunk], relevant_flags: list[bool]) -> llm_grader.LlmRetrievalGrading:
    judgements = [
        llm_grader.ChunkRelevance(chunk_id=c.chunk_id, relevant=flag, reason="ok" if flag else "irrelevant")
        for c, flag in zip(chunks, relevant_flags)
    ]
    rel_count = sum(1 for flag in relevant_flags if flag)
    return llm_grader.LlmRetrievalGrading(
        judgements=judgements,
        relevant_count=rel_count,
        failed_count=0,
        has_relevant_evidence=rel_count > 0,
        reason=f"{rel_count} of {len(chunks)} chunks judged relevant",
    )


# 1. Compound analytical / evaluation query understanding & prompt guidance
def test_compound_evaluation_intent_and_prompt_guidance():
    question = "Tell me about this PDF. Is he suitable for an AI Engineer role?"
    intent = query_intent.classify_intent(question)

    assert intent is query_intent.QueryIntent.EVALUATION
    assert query_intent.prefers_page_order(intent) is True
    assert query_intent.requires_stronger_evidence(intent) is True

    text = prompt.build_baseline_prompt(question, "[Source: Page 1]\nBuilt RAG systems.", intent=intent)
    assert "ONLY" in text
    assert "not available" in text.lower()
    assert "Do not invent" in text
    assert "Verdict" in text
    assert "Documented Facts" in text
    assert "Missing or Unverified Evidence" in text

    # Default / GENERAL prompt stays identical to original baseline.
    baseline = prompt.build_baseline_prompt("What is this?", "ctx")
    assert baseline == prompt.build_baseline_prompt(
        "What is this?", "ctx", intent=query_intent.QueryIntent.GENERAL
    )
    assert "Question type:" not in baseline


def test_generator_passes_intent_to_prompt():
    class FakeLLM:
        def __init__(self):
            self.last_prompt = None

        def complete(self, prompt_text, *, max_tokens=512):
            self.last_prompt = prompt_text
            return "Verdict: Partially suitable [Source: Page 1]"

    fake = FakeLLM()
    generator.generate_answer(
        "Is this candidate suitable for ML?",
        "[Source: Page 1]\nPython and PyTorch.",
        client=fake,
        intent=query_intent.QueryIntent.EVALUATION,
    )
    assert fake.last_prompt is not None
    assert "Evaluation / suitability assessment" in fake.last_prompt


# 2. Summarization intent & page-order sorting
def test_summarization_intent_and_page_sorting():
    intent = query_intent.classify_intent("Give me an overview of this report")
    assert intent is query_intent.QueryIntent.SUMMARIZATION
    assert query_intent.prefers_page_order(intent) is True

    chunks = [
        _chunk(3, "page three", index=2),
        _chunk(1, "page one", index=0),
        _chunk(None, "unknown page", index=1),
        _chunk(2, "page two", index=3),
    ]
    ordered = context_builder.select_chunks(chunks, sort_by_page=True)
    assert [c.page_number for c in ordered] == [1, 2, 3, None]


# 3. Extraction intent & context selection (dedup, filtering, char budget)
def test_extraction_intent_and_context_selection():
    assert query_intent.classify_intent("List all technologies mentioned") is query_intent.QueryIntent.EXTRACTION

    c1 = _chunk(1, "Python   FastAPI", index=0)
    c1_dup = _chunk(1, "Python FastAPI", index=1)
    c2 = _chunk(2, "PostgreSQL pgvector", index=2)
    c3 = _chunk(3, "Irrelevant boilerplate", index=3)

    selected = context_builder.select_chunks(
        [c1, c1_dup, c2, c3],
        deduplicate=True,
        relevant_chunk_ids={c1.chunk_id, c1_dup.chunk_id, c2.chunk_id},
    )
    assert [c.chunk_id for c in selected] == [c1.chunk_id, c2.chunk_id]

    # Char budget keeps at least the first chunk and drops trailing chunks over budget.
    budgeted = context_builder.select_chunks(
        [c1, c2],
        max_chars=len("[Source: Page 1]\nPython   FastAPI") + 5,
    )
    assert len(budgeted) == 1
    assert budgeted[0].chunk_id == c1.chunk_id

    # If relevant_chunk_ids matches nothing, fall back to original chunks.
    fallback = context_builder.select_chunks([c1, c2], relevant_chunk_ids={uuid.uuid4()})
    assert [c.chunk_id for c in fallback] == [c1.chunk_id, c2.chunk_id]


# 4. Missing-evidence / fact verification intent & answer quality
def test_fact_verification_intent_and_missing_evidence_quality():
    question = "Does the candidate have Kubernetes experience?"
    intent = query_intent.classify_intent(question)
    assert intent is query_intent.QueryIntent.FACT_VERIFICATION

    good = answer_quality.evaluate_answer_quality(
        question,
        "Not stated in the document. Kubernetes is not mentioned in the retrieved pages [Source: Page 1].",
        intent,
    )
    assert good.addresses_intent is True
    assert good.has_citations is True
    assert good.score == 1.0

    bad = answer_quality.evaluate_answer_quality(
        question,
        "The candidate built FastAPI services and PostgreSQL databases.",
        intent,
    )
    assert bad.addresses_intent is False
    assert bad.score < good.score


# 5. Comparison intent & answer quality
def test_comparison_intent_and_answer_quality():
    question = "Compare the candidate's skills against the backend requirements"
    intent = query_intent.classify_intent(question)
    assert intent is query_intent.QueryIntent.COMPARISON

    result = answer_quality.evaluate_answer_quality(
        question,
        "Strong overlap on Python and FastAPI [Source: Page 1]; gap on distributed tracing [Source: Page 2].",
        intent,
    )
    assert result.addresses_intent is True
    assert result.has_citations is True
    assert result.score == 1.0


# 6. 0/5 similarity vs 5/5 LLM rescue AND analytical coverage gating
def test_zero_similarity_all_llm_relevant_records_llm_rescued_decision(db_session, monkeypatch):
    session = _with_processed_document(db_session)
    question = "Tell me about this PDF. Is he suitable for an AI Engineer role?"
    chunks = [_chunk(i + 1, f"chunk {i + 1}", i, score=0.35) for i in range(5)]

    monkeypatch.setattr(rag_service.retriever, "retrieve", lambda *a, **k: chunks)
    monkeypatch.setattr(
        rag_service.llm_grader,
        "grade_relevance",
        lambda q, cs, **_: _llm_grading_for(cs, [True] * 5),
    )
    monkeypatch.setattr(
        rag_service.grounding,
        "grade_grounding",
        lambda q, ctx, ans, **_: grounding_module.GroundingResult(score=1.0, reason="grounded"),
    )
    monkeypatch.setattr(
        rag_service.generator,
        "generate_answer",
        lambda q, ctx, **_: (
            "Verdict: Partially suitable. Strengths include RAG [Source: Page 1]. "
            "Missing evidence: production scale metrics are not mentioned."
        ),
    )

    result = rag_service.answer_question(db_session, session.id, question)
    assert result.query_intent is query_intent.QueryIntent.EVALUATION
    assert result.retrieval_grading is not None and result.retrieval_grading.sufficient is False
    assert result.retrieval_decision is rag_service.RetrievalDecision.LLM_RESCUED
    assert result.evidence_coverage == 1.0
    assert result.failure_category is None
    assert result.attempts == 1
    assert result.answer_quality is not None
    assert result.answer_quality.addresses_intent is True


def test_analytical_single_llm_hit_triggers_rewrite_before_rescue(db_session, monkeypatch):
    session = _with_processed_document(db_session)
    question = "Is he suitable for an AI Engineer role?"
    first_chunks = [_chunk(i + 1, f"first {i + 1}", i, score=0.35) for i in range(5)]
    second_chunks = [_chunk(i + 1, f"second {i + 1}", i, score=0.38) for i in range(5)]
    retrieve_calls: list[str] = []

    def fake_retrieve(db, sid, q, top_k=None):
        retrieve_calls.append(q)
        return first_chunks if q == question else second_chunks

    def fake_llm_grade(q, cs, **_):
        if cs is first_chunks:
            return _llm_grading_for(cs, [True, False, False, False, False])
        return _llm_grading_for(cs, [True, True, False, False, False])

    monkeypatch.setattr(rag_service.retriever, "retrieve", fake_retrieve)
    monkeypatch.setattr(rag_service.llm_grader, "grade_relevance", fake_llm_grade)
    monkeypatch.setattr(
        rag_service.query_rewriter,
        "rewrite_query",
        lambda *a, **k: "AI Engineer projects Python RAG experience",
    )
    monkeypatch.setattr(
        rag_service.grounding,
        "grade_grounding",
        lambda q, ctx, ans, **_: grounding_module.GroundingResult(score=0.95, reason="ok"),
    )
    monkeypatch.setattr(
        rag_service.generator,
        "generate_answer",
        lambda q, ctx, **_: "Verdict: Partially suitable based on RAG work [Source: Page 1]. Missing deployment metrics.",
    )

    result = rag_service.answer_question(db_session, session.id, question)
    assert len(retrieve_calls) == 2
    assert result.attempts == 2
    assert result.healed is True
    assert result.retrieval_decision is rag_service.RetrievalDecision.LLM_RESCUED
    assert result.evidence_coverage == 0.4
    assert any(step.action is rag_service.HealingAction.QUERY_REWRITE for step in result.healing_steps)


# 7. Grounding receives original_question on retry (not rewritten query)
def test_grounding_checks_original_question_after_rewrite(db_session, monkeypatch):
    session = _with_processed_document(db_session)
    question = "Is he suitable for an AI Engineer role?"
    rewritten = "RAG FastAPI LLM candidate skills"
    captured_grounding_questions: list[str] = []

    def fake_retrieve(db, sid, q, top_k=None):
        if q == question:
            return [_chunk(1, "weak", 0, score=0.3)]
        return [_chunk(1, "RAG FastAPI LLM", 0, score=0.9)]

    def fake_grade_grounding(q, ctx, ans, **_):
        captured_grounding_questions.append(q)
        return grounding_module.GroundingResult(score=1.0, reason="ok")

    monkeypatch.setattr(rag_service.retriever, "retrieve", fake_retrieve)
    monkeypatch.setattr(
        rag_service.llm_grader,
        "grade_relevance",
        lambda q, cs, **_: _llm_grading_for(cs, [q != question for _ in cs]),
    )
    monkeypatch.setattr(rag_service.query_rewriter, "rewrite_query", lambda *a, **k: rewritten)
    monkeypatch.setattr(rag_service.grounding, "grade_grounding", fake_grade_grounding)
    monkeypatch.setattr(
        rag_service.generator,
        "generate_answer",
        lambda q, ctx, **_: "Verdict: Suitable [Source: Page 1]. No production SLA details mentioned.",
    )

    result = rag_service.answer_question(db_session, session.id, question)
    assert result.rewritten_query == rewritten
    assert captured_grounding_questions == [question]


# 8. Grounding != Answer quality separation
def test_grounding_and_answer_quality_are_independent(db_session, monkeypatch):
    session = _with_processed_document(db_session)
    question = "Is this candidate suitable for a Senior AI Architect role?"
    chunks = [_chunk(1, "Built a small Python API in 2024.", 0, score=0.9)]

    monkeypatch.setattr(rag_service.retriever, "retrieve", lambda *a, **k: chunks)
    monkeypatch.setattr(
        rag_service.llm_grader,
        "grade_relevance",
        lambda q, cs, **_: _llm_grading_for(cs, [True]),
    )
    monkeypatch.setattr(
        rag_service.grounding,
        "grade_grounding",
        lambda q, ctx, ans, **_: grounding_module.GroundingResult(score=1.0, reason="faithful"),
    )
    # Literal grounded summary that fails to give a suitability verdict or note gaps.
    monkeypatch.setattr(
        rag_service.generator,
        "generate_answer",
        lambda q, ctx, **_: "The candidate built a small Python API in 2024 [Source: Page 1].",
    )

    result = rag_service.answer_question(db_session, session.id, question)
    assert result.grounding_score == 1.0
    assert result.answer_quality is not None
    assert result.answer_quality.addresses_intent is False
    assert result.answer_quality.has_citations is True
    assert result.answer_quality.score < 1.0
    assert any("verdict" in note.lower() for note in result.answer_quality.notes)


# 9. Relevance prompt explicitly filters broad filler phrases
def test_relevance_prompt_warns_against_broad_filler_clauses():
    text = relevance_prompt.build_relevance_prompt(
        "Tell me about this PDF. Is he suitable for AI?",
        "References available upon request.",
    )
    assert "core objective" in text
    assert "tell me about this PDF" in text


# 10. API schemas support new additive metadata cleanly
def test_query_response_schema_exposes_decision_intent_and_quality():
    payload = QueryResponse(
        answer="Verdict: Suitable [Source: Page 1]",
        sources=[],
        retrieval_grading=QueryRetrievalGrading(
            sufficient=False,
            threshold=0.65,
            relevant_count=0,
            low_relevance_count=5,
            best_score=0.39,
            average_score=0.34,
            reason="no chunk meets the similarity threshold 0.65 (best score 0.3900)",
            decision=rag_service.RetrievalDecision.LLM_RESCUED,
            evidence_coverage=1.0,
        ),
        query_intent=query_intent.QueryIntent.EVALUATION,
        answer_quality=AnswerQualityResponse(
            score=1.0,
            addresses_intent=True,
            has_citations=True,
            notes=[],
        ),
    )
    data = payload.model_dump()
    assert data["query_intent"] == "EVALUATION"
    assert data["retrieval_grading"]["decision"] == "LLM_RESCUED"
    assert data["retrieval_grading"]["evidence_coverage"] == 1.0
    assert data["answer_quality"]["addresses_intent"] is True
