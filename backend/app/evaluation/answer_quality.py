"""Deterministic answer-quality / completeness check (0 extra LLM calls).

Evaluates whether a generated answer structurally addresses the user's
question intent, kept intentionally separate from ``grounding.py``:
- ``grounding_score`` measures faithfulness to the retrieved evidence.
- ``answer_quality`` measures whether the answer actually fulfills what the
  user asked (e.g. a grounded literal summary still fails completeness on an
  ``EVALUATION`` question asking for suitability and gaps).
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field

from app.retrieval.query_intent import QueryIntent

_CITATION_RE = re.compile(r"\[Source:\s*Page\s+(?:\d+|unknown)\]", re.I)

_VERDICT_RE = re.compile(
    r"\b(suitable|not suitable|partially suitable|strong fit|moderate fit|weak fit|"
    r"good fit|limited fit|qualified|partially qualified|verdict|assessment|"
    r"overall|conclusion|yes\b|no\b|cannot determine|insufficient evidence|"
    r"strong match|partial match|likely fit|unlikely fit)\b",
    re.I,
)

_GAP_OR_EVIDENCE_RE = re.compile(
    r"\b(missing|not mentioned|not provided|not specified|no evidence|"
    r"unverified|gap|gaps|weakness|weaknesses|limitation|limitations|"
    r"unclear|not available|lacks|lacking|does not (?:mention|specify|state|show|include))\b",
    re.I,
)

_COMPARISON_RE = re.compile(
    r"\b(compare|comparison|align|aligns|alignment|match|matches|matching|"
    r"similar|difference|differences|versus|vs\.?|overlap|gap|gaps|exceeds|falls short)\b",
    re.I,
)

_EXPERIENCE_SECTION_HEADING_RE = re.compile(
    r"(?im)^#{1,3}\s*(?:professional experience|internship experience|"
    r"freelance experience|technical projects|certifications|"
    r"professional experience summary)\b"
)
_EXPERIENCE_MISSING_OR_SUMMARY_RE = re.compile(
    r"\b(?:cannot be calculated|no documented employment|not mentioned|"
    r"not provided|not available|no professional experience|not specified|"
    r"no employment|missing)\b",
    re.I,
)


@dataclass(frozen=True)
class AnswerQualityResult:
    """Deterministic assessment of how well an answer addresses the intent."""

    score: float
    addresses_intent: bool
    has_citations: bool
    notes: list[str] = field(default_factory=list)


def evaluate_answer_quality(
    question: str,
    answer: str,
    intent: QueryIntent,
    *,
    evidence_incomplete: bool = False,
) -> AnswerQualityResult:
    """Score ``answer`` against ``intent`` deterministically without LLM calls."""
    text = (answer or "").strip()
    if not text:
        return AnswerQualityResult(
            score=0.0,
            addresses_intent=False,
            has_citations=False,
            notes=["Answer is empty."],
        )

    has_citations = bool(_CITATION_RE.search(text))
    notes: list[str] = []
    checks: list[bool] = []

    if intent is QueryIntent.EVALUATION:
        has_verdict = bool(_VERDICT_RE.search(text))
        has_gaps = bool(_GAP_OR_EVIDENCE_RE.search(text))
        checks.extend([has_verdict, has_gaps])
        if not has_verdict:
            notes.append("Missing a direct suitability verdict or overall assessment.")
        if not has_gaps:
            notes.append("Does not call out gaps, limitations, or unverified evidence.")
        addresses_intent = has_verdict
    elif intent is QueryIntent.COMPARISON:
        has_comparison = bool(_COMPARISON_RE.search(text))
        checks.append(has_comparison)
        if not has_comparison:
            notes.append("Does not explicitly compare, contrast, or map alignment.")
        addresses_intent = has_comparison
    elif intent is QueryIntent.EXPERIENCE:
        has_sections = bool(_EXPERIENCE_SECTION_HEADING_RE.search(text))
        has_clarity = bool(
            _EXPERIENCE_MISSING_OR_SUMMARY_RE.search(text)
            or re.search(r"\b(?:years?|months?|present|\d{4})\b", text, re.I)
        )
        checks.extend([has_sections, has_clarity])
        if not has_sections:
            notes.append(
                "Missing structured experience category headings (e.g. Professional Experience vs Technical Projects)."
            )
        if not has_clarity:
            notes.append(
                "Does not clearly state documented dates/duration or note missing employment details."
            )
        addresses_intent = has_sections
    elif intent is QueryIntent.PROJECTS:
        has_structure = bool(
            re.search(r"(?m)^\s*(?:[-*•]|\d+[.)]|#{1,3})\s+\S", text)
        ) or len(text.split()) >= 12
        checks.append(has_structure)
        if not has_structure:
            notes.append("Project summary is very brief or unstructured.")
        addresses_intent = has_structure
    elif intent is QueryIntent.ANALYTICAL:
        has_structure = bool(
            re.search(r"(?m)^\s*(?:[-*•]|\d+[.)]|#{1,3})\s+\S", text)
        ) or len(text.split()) >= 25
        has_reasoning = bool(_VERDICT_RE.search(text) or _GAP_OR_EVIDENCE_RE.search(text))
        checks.extend([has_structure, has_reasoning])
        if not has_reasoning:
            notes.append("Reads like raw facts without analytical judgment or gaps.")
        if not has_structure:
            notes.append("Answer is very brief for an analytical question.")
        addresses_intent = has_reasoning
    elif intent is QueryIntent.FACT_VERIFICATION:
        has_direct = bool(_VERDICT_RE.search(text) or _GAP_OR_EVIDENCE_RE.search(text))
        checks.append(has_direct)
        if not has_direct:
            notes.append("Does not give a direct yes/no or missing-evidence framing.")
        addresses_intent = has_direct
    elif intent is QueryIntent.EXTRACTION:
        has_items = bool(
            re.search(r"(?m)^\s*(?:[-*•]|\d+[.)]|#{1,3})\s+\S", text)
        ) or "," in text or len(text.split()) >= 5
        checks.append(has_items)
        if not has_items:
            notes.append("Extracted answer may be incomplete.")
        addresses_intent = has_items
    elif intent is QueryIntent.SUMMARIZATION:
        has_substance = len(text.split()) >= 15
        checks.append(has_substance)
        if not has_substance:
            notes.append("Summary is very short.")
        addresses_intent = has_substance
    else:
        has_substance = len(text.split()) >= 5
        checks.append(has_substance)
        addresses_intent = has_substance

    # Citations are weighted lightly as a supporting signal.
    checks.append(has_citations)
    if not has_citations:
        notes.append("No inline [Source: Page N] citations included.")

    if evidence_incomplete:
        checks.append(False)
        notes.append(
            "Retrieved document evidence is incomplete; answer cannot be treated as exhaustive."
        )
        addresses_intent = False

    score = round(sum(1 for ok in checks if ok) / len(checks), 2) if checks else 1.0
    if not notes:
        notes.append(f"Addresses {intent.value.lower().replace('_', ' ')} intent with citations.")

    return AnswerQualityResult(
        score=score,
        addresses_intent=addresses_intent,
        has_citations=has_citations,
        notes=notes,
    )
