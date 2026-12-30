"""LLM retrieval-relevance grading prompts (single-chunk and batch).

Instructs the model to act as a retrieval-quality judge: decide whether
retrieved document chunks contain information that directly helps answer the
user's question. The model never answers the question and must not use outside
knowledge. Both prompts ask for strictly structured JSON so the grader can
parse machine-readable verdicts instead of free-form prose.
"""

from __future__ import annotations

from app.retrieval.query_intent import QueryIntent
from app.retrieval.vector_store import RetrievedChunk

_SYSTEM_PROMPT = (
    "You are an expert retrieval-quality judge. You evaluate whether "
    "retrieved document chunks contain information that is relevant for "
    "answering a user's question. You do NOT answer the question yourself. "
    "Judge ONLY the chunk content supplied below; do not use any outside "
    "knowledge."
)

_JSON_FORMAT = (
    '{"relevant": true, "reason": "one short sentence explaining the judgement"}'
)

_BATCH_JSON_FORMAT = (
    '{"judgements": ['
    '{"chunk_id": "<exact chunk_id>", "relevant": true, "reason": "one short sentence"}'
    '], "summary": "one short sentence summarizing overall relevance"}'
)

_INTENT_RELEVANCE_RULES: dict[QueryIntent, str] = {
    QueryIntent.EXPERIENCE: (
        "Intent-specific relevance rules (EXPERIENCE):\n"
        "- PROFESSIONAL_EXPERIENCE, INTERNSHIP, and FREELANCE chunks are relevant "
        "when they describe actual roles, employers, internships, or client work "
        "(note the category clearly in your reason).\n"
        "- PROJECTS chunks do NOT establish professional employment; mark them "
        "NOT relevant when the question asks specifically for professional/work "
        "experience, years of employment, or employers.\n"
        "- CERTIFICATIONS chunks (including virtual internships) do NOT establish "
        "professional employment; mark them NOT relevant.\n"
        "- TECHNICAL_SKILLS chunks alone do NOT establish professional employment; "
        "mark them NOT relevant."
    ),
    QueryIntent.PROJECTS: (
        "Intent-specific relevance rules (PROJECTS):\n"
        "- PROJECTS chunks are relevant when they describe developed projects.\n"
        "- PROFESSIONAL_EXPERIENCE / employment history chunks should NOT be marked "
        "relevant as project evidence unless the question explicitly asks about "
        "projects built during employment.\n"
        "- EDUCATION, contact headers, and TECHNICAL_SKILLS alone are NOT relevant."
    ),
}


def build_relevance_prompt(question: str, chunk: str) -> str:
    """Assemble the single-chunk LLM relevance-grading prompt."""
    return (
        f"{_SYSTEM_PROMPT}\n\n"
        f"Question:\n{question}\n\n"
        f"Retrieved chunk:\n{chunk}\n\n"
        "Is the information in this chunk relevant to answering the question? "
        "A chunk is relevant only when it contains information that could "
        "directly help answer the question's core objective (not merely broad "
        "introductory phrases like 'tell me about this PDF' when a specific "
        "fact, comparison, or evaluation is requested). Related-but-insufficient "
        "information and irrelevant information are both NOT relevant. Merely "
        "sharing keywords or the same general topic does NOT make a chunk "
        "relevant.\n\n"
        f"Respond with ONLY a single JSON object, exactly in this form:\n"
        f"{_JSON_FORMAT}"
    )


def build_batch_relevance_prompt(
    question: str,
    chunks: list[RetrievedChunk],
    *,
    intent: QueryIntent | None = None,
) -> str:
    """Assemble a single batched prompt grading all ``chunks`` at once.

    Each chunk includes its stable ``chunk_id``, ``section``, and
    ``page_number`` so the judge can apply section-aware rules without issuing
    one LLM request per chunk.
    """
    blocks: list[str] = []
    for chunk in chunks:
        section = chunk.section or "UNKNOWN"
        page = chunk.page_number if chunk.page_number is not None else "unknown"
        blocks.append(
            f"[chunk_id={chunk.chunk_id} | section={section} | page={page}]\n"
            f"{chunk.content}"
        )
    chunks_text = "\n\n---\n\n".join(blocks)

    intent_rule = _INTENT_RELEVANCE_RULES.get(intent) if intent is not None else None
    intent_block = f"{intent_rule}\n\n" if intent_rule else ""

    return (
        f"{_SYSTEM_PROMPT}\n\n"
        f"Question:\n{question}\n\n"
        f"{intent_block}"
        "Evaluate EACH retrieved chunk below independently. A chunk is relevant "
        "only when it contains information that directly helps answer the "
        "question's core objective (not merely broad introductory phrases like "
        "'tell me about this PDF' when a specific fact, comparison, or evaluation "
        "is requested). Merely sharing keywords or the same general topic does "
        "NOT make a chunk relevant.\n\n"
        f"Retrieved chunks ({len(chunks)} total):\n\n{chunks_text}\n\n"
        "Return ONLY one JSON object containing exactly ONE judgement for every "
        "chunk_id listed above (copy each chunk_id verbatim):\n"
        f"{_BATCH_JSON_FORMAT}"
    )
