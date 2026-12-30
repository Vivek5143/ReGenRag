"""Deterministic query-intent classification for ReGenRAG (Phase 4).

Classifies user questions without making any additional LLM call so context
construction, retrieval sufficiency policy, and answer generation prompts can
adapt to what the user is actually asking.
"""

from __future__ import annotations

import re
from enum import Enum


class QueryIntent(str, Enum):
    """Supported user question intents."""

    EVALUATION = "EVALUATION"
    COMPARISON = "COMPARISON"
    ANALYTICAL = "ANALYTICAL"
    EXPERIENCE = "EXPERIENCE"
    PROJECTS = "PROJECTS"
    FACT_VERIFICATION = "FACT_VERIFICATION"
    EXPLANATION = "EXPLANATION"
    EXTRACTION = "EXTRACTION"
    FOLLOW_UP = "FOLLOW_UP"
    SUMMARIZATION = "SUMMARIZATION"
    GENERAL = "GENERAL"


# Ordered from most specific / higher-order to broadest so compound questions
# like "Tell me about this PDF. Is he suitable for the AI Engineer role?"
# resolve to EVALUATION rather than SUMMARIZATION.
_PATTERNS: tuple[tuple[QueryIntent, tuple[re.Pattern[str], ...]], ...] = (
    (
        QueryIntent.EVALUATION,
        (
            re.compile(
                r"\b(suitable|suitability|good fit|strong fit|right fit|qualified|qualify|"
                r"fit for|ready for|hire|hiring|recommend|worth|should (?:we|i)|"
                r"evaluate|assess|assessment|strengths?\s+and\s+(?:weaknesses?|gaps?)|"
                r"pros?\s+and\s+cons?)\b",
                re.I,
            ),
        ),
    ),
    (
        QueryIntent.COMPARISON,
        (
            re.compile(
                r"\b(compare|comparison|versus|vs\.?|difference(?:s)? between|"
                r"(?:their|key|main|important)\s+differences?|"
                r"differently|distinguish(?:es|ing)?|"
                r"match(?:es)? (?:against|with|the)|align(?:s|ment)? with|"
                r"against the (?:job|jd|requirements?)|how does .+ compare)\b",
                re.I,
            ),
        ),
    ),
    (
        QueryIntent.ANALYTICAL,
        (
            re.compile(
                r"\b(why|strongest|weakest|best|most relevant|most important|"
                r"implications?|impact|gaps?|weakness(?:es)?|risks?|trade[- ]?offs?|"
                r"how (?:strong|weak|well|effective))\b",
                re.I,
            ),
        ),
    ),
    (
        QueryIntent.EXPERIENCE,
        (
            re.compile(
                r"\b(?:work|professional|employment|industry|corporate|job|"
                r"full[- ]?time|internship|freelance|prior|past|relevant)\s+"
                r"(?:experience|history|background)\b",
                re.I,
            ),
            re.compile(
                r"\b(?:what|which|describe|summarize|list|show|tell me about|"
                r"give me)\b.{0,25}\bexperience\b",
                re.I,
            ),
            re.compile(
                r"\b(?:how many|total|number of)\s+(?:years?|months?)\s+of\s+"
                r"(?:[a-z]+\s+){0,2}experience\b",
                re.I,
            ),
            re.compile(
                r"\b(?:which|what)\s+(?:companies|organizations|employers|firms)\s+"
                r"(?:has|have|did)\b|\bemployment\s+history\b|\bwork\s+history\b|"
                r"\bworked\s+(?:for|at)\b|\btechnologies\b.{0,30}\bprofessionally\b|"
                r"\bused\s+professionally\b",
                re.I,
            ),
            re.compile(
                r"\b(?:ai|ml|machine\s+learning|software|backend|frontend|"
                r"full[- ]?stack|data|devops|cloud)\s+(?:engineer|developer|"
                r"scientist|architect|analyst)\s+experience\b",
                re.I,
            ),
        ),
    ),
    (
        QueryIntent.PROJECTS,
        (
            re.compile(
                r"\b(?:what|which|list|describe|summarize|show|tell me about)\s+"
                r"(?:[a-z]+\s+){0,2}projects?\b",
                re.I,
            ),
            re.compile(
                r"\bprojects?\s+(?:has|have|did)\s+(?:he|she|they|the\s+candidate)\s+"
                r"(?:built|developed|created|worked on|completed)\b",
                re.I,
            ),
        ),
    ),
    (
        QueryIntent.FACT_VERIFICATION,
        (
            re.compile(
                r"^\s*(does|do|did|is|are|was|were|has|have|had|can|could)\b.+\?",
                re.I,
            ),
            re.compile(
                r"\b(has experience with|have experience with|experience in|"
                r"worked with|familiar with|know[ns]? how to|"
                r"(?:does|did)\s+(?:it|the\s+(?:doc|document|pdf|resume|report|paper|candidate|he|she|they))\s+mention)\b",
                re.I,
            ),
        ),
    ),
    (
        QueryIntent.FOLLOW_UP,
        (
            re.compile(
                r"\b(in more detail|elaborate|expand on|tell me more about|"
                r"the (?:first|second|third|previous|above|last) (?:one|project|item|point|section)|"
                r"that (?:project|point|section|result)|follow[- ]?up)\b",
                re.I,
            ),
        ),
    ),
    (
        QueryIntent.EXPLANATION,
        (
            re.compile(
                r"\b(explain|how does|how did|walk me through|describe how|"
                r"what is the architecture|what does .+ do)\b",
                re.I,
            ),
        ),
    ),
    (
        QueryIntent.EXTRACTION,
        (
            re.compile(
                r"\b(list|extract|what (?:technologies|tools|skills|languages|frameworks|"
                r"certifications|projects|degrees|dates|metrics|numbers)|"
                r"which (?:technologies|tools|skills|languages|frameworks)|"
                r"who is|when did|when was|when is|on what date|what date|where did|how many)\b",
                re.I,
            ),
        ),
    ),
    (
        QueryIntent.SUMMARIZATION,
        (
            re.compile(
                r"\b(summarize|summary|overview|tl;?dr|briefly describe|"
                r"tell me about (?:this|the) (?:pdf|doc|document|file|resume|paper|report)|"
                r"what is (?:this|the) (?:pdf|doc|document|file|resume|paper|report) about|"
                r"give me an? (?:overview|summary)|main points?)\b",
                re.I,
            ),
        ),
    ),
)

_PAGE_ORDER_INTENTS = frozenset(
    {
        QueryIntent.SUMMARIZATION,
        QueryIntent.EVALUATION,
        QueryIntent.COMPARISON,
        QueryIntent.ANALYTICAL,
        QueryIntent.EXPERIENCE,
        QueryIntent.PROJECTS,
    }
)

_ANALYTICAL_RETRIEVAL_INTENTS = frozenset(
    {
        QueryIntent.EVALUATION,
        QueryIntent.COMPARISON,
        QueryIntent.ANALYTICAL,
    }
)


def classify_intent(question: str) -> QueryIntent:
    """Return the primary ``QueryIntent`` for ``question`` deterministically.

    For compound questions (e.g. summary + suitability assessment), higher-order
    intents take precedence so the answer satisfies the user's real goal.
    """
    text = (question or "").strip()
    if not text:
        return QueryIntent.GENERAL
    for intent, regexes in _PATTERNS:
        if any(pattern.search(text) for pattern in regexes):
            return intent
    return QueryIntent.GENERAL


def prefers_page_order(intent: QueryIntent) -> bool:
    """Return True when context should preserve document page order."""
    return intent in _PAGE_ORDER_INTENTS


def requires_stronger_evidence(intent: QueryIntent) -> bool:
    """Return True when weak initial similarity should trigger a rewrite first."""
    return intent in _ANALYTICAL_RETRIEVAL_INTENTS


_EXHAUSTIVE_RE = re.compile(
    r"\b(?:all|every|complete\s+list|full\s+list|entire|exhaustive)\b",
    re.I,
)
_TECH_EXTRACTION_RE = re.compile(
    r"\b(?:technolog(?:y|ies)|tech\s+stack|tools?|skills?|frameworks?|languages?)\b",
    re.I,
)


def is_exhaustive_query(question: str) -> bool:
    """Return True when the user asks for an exhaustive list (e.g. 'all projects')."""
    return bool(_EXHAUSTIVE_RE.search(question or ""))


_REFERENCE_TERM_RE = re.compile(
    r"\b(?:article|section|schedule|amendment|clause|rule)\s+\d+[a-z]?(?:-\d+[a-z]?)?\b",
    re.I,
)
_MAX_REFERENCE_TERMS = 4


def extract_reference_terms(question: str) -> tuple[str, ...]:
    """Extract explicit numbered structural/legal references from ``question``.

    For example, ``"Explain Article 32 and Article 226"`` returns
    ``("Article 32", "Article 226")``. Deduplicates case-insensitively while
    preserving query order and capping the list at 4 terms. Returns an empty
    tuple when no explicit numbered references are present.
    """
    if not question:
        return ()
    seen: set[str] = set()
    terms: list[str] = []
    for match in _REFERENCE_TERM_RE.finditer(question):
        normalized = " ".join(match.group(0).split())
        key = normalized.lower()
        if key in seen:
            continue
        seen.add(key)
        terms.append(normalized)
        if len(terms) >= _MAX_REFERENCE_TERMS:
            break
    return tuple(terms)


def target_sections_for_intent(
    intent: QueryIntent,
    question: str = "",
) -> tuple[str, ...]:
    """Return canonical section names to supplement dense retrieval for ``intent``.

    Returns an empty tuple when no section-targeted augmentation is needed so
    callers keep the existing dense-only retrieval path unchanged.
    """
    if intent is QueryIntent.EXPERIENCE:
        return ("PROFESSIONAL_EXPERIENCE", "INTERNSHIP", "FREELANCE")
    if intent is QueryIntent.PROJECTS:
        return ("PROJECTS",)
    if intent is QueryIntent.EXTRACTION and is_exhaustive_query(question):
        if _TECH_EXTRACTION_RE.search(question):
            return (
                "TECHNICAL_SKILLS",
                "PROJECTS",
                "PROFESSIONAL_EXPERIENCE",
                "INTERNSHIP",
                "FREELANCE",
            )
    return ()
