"""Baseline RAG prompt.

Deliberately simple and self-contained: the model is told to ground its answer
in the supplied context, refuse to invent facts, and say when the information
is not available. No grading, criticism, or self-healing logic here — this is
the baseline that later phases will compare against.
"""

from __future__ import annotations

from app.retrieval.query_intent import QueryIntent

_SYSTEM_PROMPT = (
    "You are a precise, evidence-grounded assistant. Answer the user's question "
    "using ONLY the context provided below. Do not invent facts that are not "
    "supported by the context. If the context does not contain enough "
    "information to answer the question, say the information is not available "
    "in the provided document. Answer the exact question directly first and "
    "avoid padding with unrelated details from retrieved excerpts. When the "
    "context contains both historical and amended/current information, reconcile "
    "them explicitly and state the current position rather than reporting an "
    "outdated fact alone. If the context gives a related but different fact "
    "(such as an enforcement/commencement date instead of an adoption date), "
    "note that distinction explicitly and state when the exact requested fact "
    "is not in the provided excerpts. When you use information from the context, "
    "cite the source page shown in its [Source: Page N] marker. "
    "Format answers cleanly in standard Markdown: use ### headings and separate "
    "sections for distinct topics or items, use bullet lists for detailed "
    "descriptions, and use Markdown tables only for compact comparisons with "
    "short cell values (never put long descriptions or bullet lists inside table "
    "cells). Do not emit HTML tags (such as <br> or \\<br>). Keep "
    "[Source: Page N] citations readable and attached to the facts they support."
)

_SECTION_INTEGRITY_RULE = (
    "Section classification rules:\n"
    "- Respect the [Section: ...] label attached to each context block.\n"
    "- Keep PROFESSIONAL_EXPERIENCE, INTERNSHIP, FREELANCE, PROJECTS, and "
    "CERTIFICATIONS strictly separate — never present items from PROJECTS or "
    "CERTIFICATIONS (including virtual internships) as corporate employment.\n"
    "- Do not assume a project was built for an employer, and preserve job "
    "titles, organizations, and dates exactly as documented.\n"
    "- Do not calculate professional experience by summing project durations."
)

_INTENT_GUIDANCE: dict[QueryIntent, str] = {
    QueryIntent.EXPERIENCE: (
        "Question type: Experience classification & extraction.\n"
        "- Strictly separate employment from internships, freelance client work, "
        "projects, and certifications/virtual internships.\n"
        "- Never classify entries under PROJECTS or CERTIFICATIONS as work "
        "experience, and never assume a project was built for an employer.\n"
        "- Preserve organizations, job titles, and dates exactly as documented.\n"
        "- Do NOT calculate total professional experience by adding project durations.\n"
        "- Include ONLY headings supported by the document (do not emit empty "
        "sections), using these headings as applicable:\n"
        "  ### Professional Experience\n"
        "  ### Internship Experience\n"
        "  ### Freelance Experience\n"
        "  ### Technical Projects\n"
        "  ### Certifications\n"
        "  ### Professional Experience Summary\n"
        "- In Professional Experience Summary, clearly distinguish verified "
        "employment durations from information that cannot be calculated "
        "(missing employment dates or no documented employment).\n"
        "- Cite [Source: Page N] for every factual claim."
    ),
    QueryIntent.PROJECTS: (
        "Question type: Projects extraction.\n"
        "- Focus on entries from the PROJECTS section (personal, academic, or "
        "independent projects), keeping them separate from corporate employment.\n"
        "- List each project under its own ### heading with bullet points for "
        "documented technologies and key contributions, citing [Source: Page N]. "
        "Avoid large multi-column tables for project descriptions. Do not assume "
        "a project was built for an employer unless explicitly stated."
    ),
    QueryIntent.EVALUATION: (
        "Question type: Evaluation / suitability assessment.\n"
        "- Start with a direct verdict (e.g., Suitable / Partially suitable / "
        "Not clearly supported / Insufficient evidence) before details.\n"
        "- Synthesize evidence across all relevant chunks instead of summarizing "
        "page by page.\n"
        "- Organize concisely with headings: **Verdict**, **Documented Facts** "
        "(strengths/evidence with [Source: Page N]), **Analytical Conclusions**, "
        "and **Missing or Unverified Evidence**.\n"
        "- Never treat missing information in the document as confirmed negative "
        "experience; label it clearly as not mentioned / unverified."
    ),
    QueryIntent.COMPARISON: (
        "Question type: Comparison / alignment.\n"
        "- State the overall alignment or key difference first.\n"
        "- Synthesize relevant evidence across chunks under clear bullet points: "
        "**Matches / Similarities**, **Differences / Gaps**, and "
        "**Unverified / Not Provided**."
    ),
    QueryIntent.ANALYTICAL: (
        "Question type: Analytical question.\n"
        "- Answer the specific analytical question directly first — do not "
        "respond with a generic document summary.\n"
        "- Distinguish **Documented Facts** from **Analytical Conclusions** "
        "and explicitly note any **Missing or Unverified Evidence**.\n"
        "- Synthesize evidence across chunks and avoid repeating chunk text."
    ),
    QueryIntent.FACT_VERIFICATION: (
        "Question type: Fact verification.\n"
        "- Lead with a direct answer: **Yes**, **No** (only if explicitly "
        "contradicted), **Partially**, or **Not stated in the document**.\n"
        "- Quote or summarize the supporting evidence with [Source: Page N], "
        "or clearly state that the document does not mention it."
    ),
    QueryIntent.EXPLANATION: (
        "Question type: Explanation.\n"
        "- Give a clear, structured explanation synthesized across the relevant "
        "chunks, keeping exact terms and citations [Source: Page N]."
    ),
    QueryIntent.EXTRACTION: (
        "Question type: Fact extraction.\n"
        "- Return a clean, concise bullet list of only the requested items "
        "with [Source: Page N] citations. Note if requested items are missing."
    ),
    QueryIntent.FOLLOW_UP: (
        "Question type: Follow-up detail.\n"
        "- Focus directly on the specific detail requested using supporting "
        "evidence with [Source: Page N] citations."
    ),
    QueryIntent.SUMMARIZATION: (
        "Question type: Summarization.\n"
        "- Provide a concise, structured overview synthesizing the key points "
        "across pages rather than copying chunks verbatim. Cite [Source: Page N]."
    ),
}

_EMPTY_CONTEXT = "[no relevant content was retrieved for this question]"


_INCOMPLETE_EVIDENCE_RULE = (
    "Completeness notice:\n"
    "- The retrieved context may NOT include all matching sections/chunks from "
    "the document. Explicitly state that the retrieved document evidence is "
    "incomplete and do NOT present your list as exhaustive."
)


def build_baseline_prompt(
    question: str,
    context: str,
    *,
    intent: QueryIntent | None = None,
    section_aware: bool = False,
    evidence_incomplete: bool = False,
) -> str:
    """Assemble the RAG prompt for ``question`` and ``context``.

    ``context`` is the output of the context builder (possibly empty). When
    ``intent`` is omitted or ``GENERAL``, ``section_aware`` is False, and
    ``evidence_incomplete`` is False, the original baseline prompt shape is
    preserved unchanged.
    """
    context_block = context if context else _EMPTY_CONTEXT
    blocks: list[str] = []
    if section_aware and intent is not QueryIntent.EXPERIENCE:
        blocks.append(_SECTION_INTEGRITY_RULE)
    guidance = _INTENT_GUIDANCE.get(intent) if intent is not None else None
    if guidance:
        blocks.append(guidance)
    if evidence_incomplete:
        blocks.append(_INCOMPLETE_EVIDENCE_RULE)
    guidance_block = ("\n\n".join(blocks) + "\n\n") if blocks else ""
    return (
        f"{_SYSTEM_PROMPT}\n\n"
        f"{guidance_block}"
        f"Context:\n{context_block}\n\n"
        f"Question: {question}\n\n"
        f"Answer:"
    )
