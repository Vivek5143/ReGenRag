"""Deterministic, context-aware document section detection for ingestion.

Classifies resume / structured document sections using standalone heading lines
plus surrounding-line context (never isolated keywords inside body prose).
Uncertain headings resolve to ``OTHER``; text without an active heading
resolves to ``UNKNOWN`` so downstream retrieval and prompts never invent a
category.

Zero LLM calls and zero external dependencies.
"""

from __future__ import annotations

import re
from collections.abc import Sequence
from dataclasses import dataclass
from enum import Enum


class SectionCategory(str, Enum):
    """Canonical section categories preserved in chunk metadata."""

    PROFESSIONAL_EXPERIENCE = "PROFESSIONAL_EXPERIENCE"
    INTERNSHIP = "INTERNSHIP"
    FREELANCE = "FREELANCE"
    PROJECTS = "PROJECTS"
    CERTIFICATIONS = "CERTIFICATIONS"
    EDUCATION = "EDUCATION"
    TECHNICAL_SKILLS = "TECHNICAL_SKILLS"
    ACHIEVEMENTS = "ACHIEVEMENTS"
    OTHER = "OTHER"
    UNKNOWN = "UNKNOWN"


# Meaningful document sections that carry structural semantics beyond
# UNKNOWN / OTHER (used to gate resume-oriented context headers & prompt rules).
MEANINGFUL_SECTION_VALUES: frozenset[str] = frozenset(
    cat.value
    for cat in SectionCategory
    if cat not in (SectionCategory.UNKNOWN, SectionCategory.OTHER)
)


# Canonical display order when grouping chunks from multiple sections.
SECTION_DISPLAY_ORDER: tuple[SectionCategory, ...] = (
    SectionCategory.PROFESSIONAL_EXPERIENCE,
    SectionCategory.INTERNSHIP,
    SectionCategory.FREELANCE,
    SectionCategory.PROJECTS,
    SectionCategory.CERTIFICATIONS,
    SectionCategory.EDUCATION,
    SectionCategory.TECHNICAL_SKILLS,
    SectionCategory.ACHIEVEMENTS,
    SectionCategory.OTHER,
    SectionCategory.UNKNOWN,
)

# Headings are short standalone labels, never bullet items or prose sentences.
_BULLET_PREFIX_RE = re.compile(r"^\s*(?:[-*•▪◦‣–—]|\d+[.)])\s+")
_MAX_HEADING_CHARS = 64
_MAX_HEADING_WORDS = 6
_NON_HEADING_TRAILING_PUNCT = (".", "?", "!", ";", ",")

# Strip numbering/decoration around a heading line before matching.
_HEADING_TRIM_RE = re.compile(r"^[\s\-*#•=:_|]+|[\s\-*#•=:_|]+$")

# Ordered from most specific to broadest so headings like
# "Internship Experience" or "Freelance & Consulting" classify into their
# dedicated categories instead of falling into PROFESSIONAL_EXPERIENCE.
_HEADING_PATTERNS: tuple[tuple[SectionCategory, tuple[re.Pattern[str], ...]], ...] = (
    (
        SectionCategory.INTERNSHIP,
        (
            re.compile(
                r"^(?:internships?|internship\s+experience|summer\s+internships?|"
                r"industrial\s+training|apprenticeships?|co-?op\s+experience)$",
                re.I,
            ),
        ),
    ),
    (
        SectionCategory.FREELANCE,
        (
            re.compile(
                r"^(?:freelance|freelancing|freelance\s+(?:work|experience|projects?)|"
                r"freelance\s*(?:&|and)\s*consulting|consulting\s+experience|"
                r"independent\s+consulting|client\s+work|contract\s+work|"
                r"self[- ]?employed(?:\s+experience)?)$",
                re.I,
            ),
        ),
    ),
    (
        SectionCategory.CERTIFICATIONS,
        (
            re.compile(
                r"^(?:certifications?|certificates?|licenses?\s*(?:&|and)\s*certifications?|"
                r"certifications?\s*(?:&|and)\s*(?:licenses?|courses?|training)|"
                r"courses?\s*(?:&|and)\s*certifications?|"
                r"training\s*(?:&|and)\s*certifications?|"
                r"professional\s+certifications?|online\s+courses?|virtual\s+internships?|"
                r"credentials?|training\s+programs?)$",
                re.I,
            ),
        ),
    ),
    (
        SectionCategory.PROJECTS,
        (
            re.compile(
                r"^(?:projects?|technical\s+projects?|personal\s+projects?|"
                r"academic\s+projects?|selected\s+projects?|key\s+projects?|"
                r"major\s+projects?|notable\s+projects?|independent\s+projects?|"
                r"side\s+projects?|open[- ]source\s+projects?|project\s+experience|"
                r"capstone\s+projects?|software\s+projects?)$",
                re.I,
            ),
        ),
    ),
    (
        SectionCategory.PROFESSIONAL_EXPERIENCE,
        (
            re.compile(
                r"^(?:professional\s+experience|work\s+experience|"
                r"employment(?:\s+history)?|career\s+history|work\s+history|"
                r"relevant\s+experience|experience|corporate\s+experience|"
                r"full[- ]?time\s+experience|job\s+experience)$",
                re.I,
            ),
        ),
    ),
    (
        SectionCategory.EDUCATION,
        (
            re.compile(
                r"^(?:education|academic\s+background|academic\s+qualifications?|"
                r"educational\s+qualifications?|qualifications?|academic\s+history)$",
                re.I,
            ),
        ),
    ),
    (
        SectionCategory.TECHNICAL_SKILLS,
        (
            re.compile(
                r"^(?:technical\s+skills?|skills?|core\s+competencies|"
                r"key\s+skills?|technologies|tech\s+stack|tools?\s*(?:&|and)\s*technologies|"
                r"programming\s+languages?|skills?\s*(?:&|and)\s*technologies|"
                r"areas?\s+of\s+expertise|competencies)$",
                re.I,
            ),
        ),
    ),
    (
        SectionCategory.ACHIEVEMENTS,
        (
            re.compile(
                r"^(?:achievements?|awards?|honors?|honours?|"
                r"awards?\s*(?:&|and)\s*(?:honors?|honours?|achievements?)|"
                r"accomplishments?|publications?|recognitions?|"
                r"extracurricular(?:\s+activities)?|hackathons?|"
                r"problem\s+solving(?:\s*(?:&|and)\s*dsa)?|"
                r"dsa|competitive\s+programming|coding\s+profiles?)$",
                re.I,
            ),
        ),
    ),
)

# Headings that are clearly real section labels, even though they do not belong
# to one of the specialized resume categories above.
_OTHER_KNOWN_HEADINGS = re.compile(
    r"^(?:summary|profile|objective|career\s+objective|professional\s+summary|"
    r"about\s+me|overview|languages?|interests?|hobbies|references?|contact|"
    r"declaration|personal\s+details?|volunteer(?:ing)?(?:\s+experience)?|"
    r"leadership|activities|additional\s+information)$",
    re.I,
)

# Context cues checked strictly on surrounding lines when a heading is generic
# (e.g. "EXPERIENCE") or ambiguous.
_INTERN_ONLY_CONTEXT_RE = re.compile(r"\b(?:intern|internship|trainee|apprentice)\b", re.I)
_FULL_TIME_ROLE_CONTEXT_RE = re.compile(
    r"\b(?:engineer|developer|analyst|manager|lead|architect|specialist|"
    r"consultant|associate|scientist|full[- ]?time|pvt\.?\s*ltd|inc\.?|llc|corp\.?)\b",
    re.I,
)
_FREELANCE_CONTEXT_RE = re.compile(r"\b(?:freelanc\w*|self[- ]?employed|contract\s+basis|client)\b", re.I)


@dataclass(frozen=True)
class SectionSpan:
    """A contiguous block of text belonging to a single document section."""

    section: SectionCategory
    heading: str | None
    text: str


def _normalize_heading(line: str) -> str:
    return " ".join(_HEADING_TRIM_RE.sub("", line).split())


def is_heading_candidate(
    line: str,
    *,
    prev_line: str | None = None,
    next_line: str | None = None,
) -> bool:
    """Return True if ``line`` looks like a standalone section heading.

    Rejects bullet points, prose sentences, dates, and overly long lines so
    isolated keywords inside descriptions never trigger a section transition.
    """
    stripped = line.strip()
    if not stripped:
        return False
    if _BULLET_PREFIX_RE.match(stripped):
        return False
    if len(stripped) > _MAX_HEADING_CHARS:
        return False
    if stripped.endswith(_NON_HEADING_TRAILING_PUNCT):
        return False
    if "|" in stripped or "@" in stripped or "http" in stripped.lower():
        return False

    cleaned = _normalize_heading(stripped)
    if not cleaned or not any(ch.isalpha() for ch in cleaned):
        return False
    if len(cleaned.split()) > _MAX_HEADING_WORDS:
        return False

    # A known canonical or generic heading line is strong evidence by itself,
    # except that a bare single-word lowercase token (e.g. "employment",
    # "qualifications", "language", "activities" wrapped from body prose) is
    # never a standalone section heading.
    if _match_heading_category(cleaned) is not None or _OTHER_KNOWN_HEADINGS.match(cleaned):
        words = cleaned.split()
        if len(words) == 1 and not any(ch.isupper() for ch in cleaned):
            return False
        return True

    # Otherwise require visual/structural heading styling: ALL CAPS, explicit
    # trailing colon, or surrounded by whitespace/start-of-page.
    letters = [ch for ch in cleaned if ch.isalpha()]
    is_all_caps = bool(letters) and all(ch.isupper() for ch in letters)
    has_colon = stripped.endswith(":")
    isolated_above = prev_line is None or not prev_line.strip()
    has_body_below = bool(next_line and next_line.strip())

    return (is_all_caps and len(cleaned.split()) <= 5) or (
        has_colon and isolated_above and has_body_below and len(cleaned.split()) <= 4
    )


def _match_heading_category(normalized_heading: str) -> SectionCategory | None:
    for category, patterns in _HEADING_PATTERNS:
        if any(pattern.match(normalized_heading) for pattern in patterns):
            return category
    return None


def classify_heading(
    heading: str,
    *,
    context_lines: list[str] | None = None,
    parent_section: SectionCategory = SectionCategory.UNKNOWN,
) -> SectionCategory:
    """Classify a detected heading using its text plus surrounding context.

    ``parent_section`` prevents items inside ``CERTIFICATIONS`` (for example,
    a "Virtual Internship" certificate line) from being promoted to
    ``INTERNSHIP`` or ``PROFESSIONAL_EXPERIENCE``.
    """
    normalized = _normalize_heading(heading)
    if not normalized:
        return SectionCategory.UNKNOWN

    # Inside CERTIFICATIONS, do not let virtual-internship sub-labels reclassify
    # certification entries as employment or internship experience.
    if parent_section is SectionCategory.CERTIFICATIONS and re.search(
        r"\bvirtual\s+internships?\b", normalized, re.I
    ):
        return SectionCategory.CERTIFICATIONS

    matched = _match_heading_category(normalized)
    if matched is SectionCategory.CERTIFICATIONS and re.search(
        r"\bvirtual\s+internships?\b", normalized, re.I
    ):
        # A standalone "VIRTUAL INTERNSHIPS" heading still represents training /
        # certification simulations rather than corporate employment.
        return SectionCategory.CERTIFICATIONS

    if matched is SectionCategory.PROFESSIONAL_EXPERIENCE and context_lines:
        # Refine generic "EXPERIENCE" headings only when the immediate entries
        # clearly represent exclusively freelance work or exclusively internships.
        sample = " ".join(line.strip() for line in context_lines[:6] if line.strip())
        if (
            normalized.lower() == "experience"
            and _INTERN_ONLY_CONTEXT_RE.search(sample)
            and not re.search(
                r"\b(?:senior|staff|principal|full[- ]?time|lead\s+engineer)\b",
                sample,
                re.I,
            )
            and not re.search(
                r"\b(?:software|ai|ml|backend|data)\s+(?:engineer|developer|scientist)\b(?!\s+intern\b)",
                sample,
                re.I,
            )
        ):
            return SectionCategory.INTERNSHIP
        if (
            normalized.lower() == "experience"
            and _FREELANCE_CONTEXT_RE.search(sample)
            and not _FULL_TIME_ROLE_CONTEXT_RE.search(sample)
        ):
            return SectionCategory.FREELANCE

    if matched is not None:
        return matched

    if _OTHER_KNOWN_HEADINGS.match(normalized):
        return SectionCategory.OTHER

    return SectionCategory.OTHER


def _is_certifications_entry_line(line: str) -> bool:
    """Return True for lines clearly denoting a certificate/virtual program."""
    return bool(
        re.search(
            r"\b(?:virtual\s+internship|certificate|certified|forage|"
            r"coursera|udemy|edx|job\s+simulation|completion)\b",
            line,
            re.I,
        )
    )


_MAX_RESUME_PAGES = 10
_SINGLE_SECTION_MAX_PAGES = 5
_RESUME_SCAN_PAGES = 5


def is_resume_like_document(pages_text: Sequence[str]) -> bool:
    """Return True when a document's structure resembles a resume / CV.

    Prevents long textbooks, reports, and general PDFs (for example a polity
    textbook containing words like "Education", "Qualifications", or
    "employment") from being assigned resume-specific section categories.

    Criteria (conservative, zero LLM calls):
    - Resumes are short documents (at most 10 pages).
    - Within the first 5 pages, either:
      * at least 2 distinct canonical resume section headings appear, OR
      * (for short <= 5 page documents) at least 1 explicit multi-word
        canonical resume heading appears (e.g. "WORK EXPERIENCE",
        "TECHNICAL PROJECTS", "TECHNICAL SKILLS").
    """
    if not pages_text or len(pages_text) > _MAX_RESUME_PAGES:
        return False

    seen_categories: set[SectionCategory] = set()
    has_multi_word_heading = False

    for page_text in pages_text[:_RESUME_SCAN_PAGES]:
        if not page_text:
            continue
        lines = page_text.split("\n")
        for idx, raw_line in enumerate(lines):
            prev_line = lines[idx - 1] if idx > 0 else None
            next_line = lines[idx + 1] if idx + 1 < len(lines) else None
            if not is_heading_candidate(raw_line, prev_line=prev_line, next_line=next_line):
                continue
            normalized = _normalize_heading(raw_line)
            matched = _match_heading_category(normalized)
            if matched is None:
                continue
            seen_categories.add(matched)
            if len(normalized.split()) >= 2:
                has_multi_word_heading = True
            if len(seen_categories) >= 2:
                return True

    return len(pages_text) <= _SINGLE_SECTION_MAX_PAGES and has_multi_word_heading


def split_into_sections(
    text: str,
    *,
    initial_section: SectionCategory = SectionCategory.UNKNOWN,
    initial_heading: str | None = None,
    allow_resume_sections: bool = True,
) -> list[SectionSpan]:
    """Split cleaned page text into ordered ``SectionSpan`` blocks.

    Keeps each heading line attached to the body lines that follow it, carries
    ``initial_section`` / ``initial_heading`` forward across page breaks, and
    never classifies body prose using isolated keywords alone. When
    ``allow_resume_sections`` is False (non-resume documents such as textbooks
    or reports), text stays ``UNKNOWN`` instead of being mislabeled with
    resume categories like ``PROFESSIONAL_EXPERIENCE`` or ``EDUCATION``.
    """
    if not text or not text.strip():
        return []

    if not allow_resume_sections:
        return [
            SectionSpan(
                section=SectionCategory.UNKNOWN,
                heading=None,
                text=text.strip(),
            )
        ]

    lines = text.split("\n")
    spans: list[SectionSpan] = []

    current_section = initial_section
    current_heading = initial_heading
    buffer: list[str] = []

    def flush() -> None:
        block = "\n".join(buffer).strip()
        if block:
            spans.append(
                SectionSpan(
                    section=current_section,
                    heading=current_heading,
                    text=block,
                )
            )
        buffer.clear()

    for idx, raw_line in enumerate(lines):
        prev_line = lines[idx - 1] if idx > 0 else None
        next_line = lines[idx + 1] if idx + 1 < len(lines) else None

        if is_heading_candidate(raw_line, prev_line=prev_line, next_line=next_line):
            normalized = _normalize_heading(raw_line)
            # Guard against certificate lines inside CERTIFICATIONS flipping the
            # section (e.g. "Forage Virtual Internship" on its own line).
            if current_section is SectionCategory.CERTIFICATIONS and (
                _is_certifications_entry_line(raw_line)
                and (
                    _match_heading_category(normalized) is None
                    or re.search(r"\bvirtual\s+internships?\b", normalized, re.I)
                )
            ):
                buffer.append(raw_line)
                continue

            next_category = classify_heading(
                raw_line,
                context_lines=lines[idx + 1 : idx + 7],
                parent_section=current_section,
            )
            # Only start a new span when this actually looks like a recognized
            # section heading or an isolated styled heading (avoid fragmenting on
            # random uppercase acronyms/names inside a section like "PYTHON").
            is_known = (
                _match_heading_category(normalized) is not None
                or _OTHER_KNOWN_HEADINGS.match(normalized) is not None
            )
            if is_known:
                flush()
                current_section = next_category
                current_heading = normalized
                buffer.append(raw_line)
                continue

        buffer.append(raw_line)

    flush()
    return spans
