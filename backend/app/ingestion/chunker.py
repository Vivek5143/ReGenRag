"""Document chunking.

Splits cleaned page text into deterministic, character-based chunks while
preserving section and page metadata. Chunks never span pages or distinct
document sections, so every chunk carries an exact ``page_number`` and
``section`` for later citation and section-targeted retrieval.

Preferred split boundaries (in order):
1. Section boundaries (via ``sections.split_into_sections``)
2. Project / experience entry boundaries (non-bullet title/header lines)
3. Paragraph (``\\n\\n``) and line (``\\n``) boundaries
4. Sentence boundaries (``. ``, ``! ``, ``? ``)
5. Word boundaries (whitespace — avoids cutting words mid-token)
"""

from __future__ import annotations

import re
from dataclasses import dataclass

from app.ingestion.loader import LoadedPage
from app.ingestion.sections import (
    SectionCategory,
    is_resume_like_document,
    split_into_sections,
)

# Detect a likely project or experience entry header line (non-bullet line with
# a title separator, date range, or "Technologies:" label). Used solely as a
# preferred split boundary inside a section so entries stay intact.
_BULLET_LINE_RE = re.compile(r"^\s*(?:[-*•▪◦‣–—]|\d+[.)])\s+")
_ENTRY_HEADER_RE = re.compile(
    r"(?:\s[—–-]\s|\b(?:0?[1-9]|1[0-2])/\d{4}\b|\b(?:19|20)\d{2}\s*[—–-]\s*(?:(?:19|20)\d{2}|present)\b|"
    r"\btechnologies\s*:)",
    re.I,
)


@dataclass
class Chunk:
    """A single chunk: sequential index, content, page, and source metadata."""

    chunk_index: int
    content: str
    page_number: int
    metadata: dict


def _is_entry_boundary_line(line: str, prev_line: str | None) -> bool:
    """Return True when ``line`` appears to start a new project/role entry."""
    stripped = line.strip()
    if not stripped or _BULLET_LINE_RE.match(stripped):
        return False
    # Never split right between a project title and its immediate Technologies line.
    if stripped.lower().startswith("technologies:") and prev_line and prev_line.strip():
        return False
    if len(stripped) > 120:
        return False
    return bool(_ENTRY_HEADER_RE.search(stripped))


def _find_entry_boundary(text: str, low: int, high: int) -> int | None:
    """Return the index right before the last entry header in ``[low, high)``."""
    # Search line starts inside the window from the end so chunks stay well-filled.
    pos = high
    while pos > low:
        nl = text.rfind("\n", low - 1 if low > 0 else 0, pos)
        line_start = nl + 1 if nl != -1 else -1
        if line_start < low:
            break
        line_end = text.find("\n", line_start)
        if line_end == -1:
            line_end = len(text)
        line = text[line_start:line_end]
        prev_start = text.rfind("\n", 0, max(0, line_start - 1)) + 1 if line_start > 0 else 0
        prev_line = text[prev_start : line_start - 1] if line_start > 0 else None
        if line_start > low and _is_entry_boundary_line(line, prev_line):
            return line_start
        if nl <= 0:
            break
        pos = nl
    return None


def _find_boundary(text: str, low: int, high: int) -> tuple[int, bool] | None:
    """Return ``(split_index, is_entry_boundary)`` within ``[low, high)``, or None.

    Order: entry header -> paragraph -> line -> sentence -> word boundary.
    """
    entry_idx = _find_entry_boundary(text, low, high)
    if entry_idx is not None:
        return entry_idx, True

    for marker in ("\n\n", "\n", ". ", "! ", "? "):
        idx = text.rfind(marker, low, high)
        if idx != -1:
            return idx + len(marker), False

    # Fall back to a word boundary so we don't slice words in half.
    ws_idx = text.rfind(" ", low, high)
    if ws_idx > low:
        return ws_idx + 1, False

    return None


def _snap_start_to_word(text: str, candidate: int, prev_start: int, end: int) -> int:
    """Advance ``candidate`` to the start of a whole word when overlap lands mid-word."""
    if candidate <= 0 or candidate >= end:
        return candidate
    # Already at the beginning of a word / line.
    if text[candidate - 1].isspace():
        return candidate
    # Prefer snapping forward to the next whitespace boundary if it still leaves
    # meaningful overlap before ``end`` and strictly progresses past ``prev_start``.
    next_nl = text.find("\n", candidate, end)
    next_sp = text.find(" ", candidate, end)
    candidates = [i for i in (next_nl, next_sp) if i != -1]
    if candidates:
        snapped = min(candidates) + 1
        if prev_start < snapped < end:
            return snapped
    return candidate


def chunk_text(
    text: str,
    *,
    chunk_size: int,
    chunk_overlap: int,
) -> list[str]:
    """Split one block of text into overlapping pieces of at most ``chunk_size``.

    Prefers splitting at project/experience entry boundaries, then paragraphs,
    lines, sentences, and word boundaries inside the back half of the window.
    Overlap starts are snapped to whole-word boundaries to avoid truncated
    leading fragments. Empty input yields an empty list.
    """
    if not text:
        return []
    if chunk_size <= 0:
        raise ValueError("chunk_size must be positive")
    if not (0 <= chunk_overlap < chunk_size):
        raise ValueError("chunk_overlap must be in [0, chunk_size)")

    pieces: list[str] = []
    start = 0
    length = len(text)
    while start < length:
        end = min(start + chunk_size, length)
        at_entry_boundary = False
        if end < length:
            window_start = max(start + 1, end - chunk_size // 2)
            found = _find_boundary(text, window_start, end)
            if found is not None and found[0] > start:
                end, at_entry_boundary = found
        piece = text[start:end].strip()
        if piece:
            pieces.append(piece)
        if end >= length:
            break
        if at_entry_boundary:
            # Keep distinct project/experience entries cleanly separated instead
            # of overlapping the previous entry's tail into the next entry.
            start = end
        elif chunk_overlap > 0:
            raw_next = end - chunk_overlap
            next_start = _snap_start_to_word(text, raw_next, start, end)
            # Avoid non-progress or re-emitting an already covered prefix.
            start = next_start if next_start > start else end
        else:
            start = end
    return pieces


def chunk_pages(
    pages: list[LoadedPage],
    *,
    document_id,
    filename: str,
    chunk_size: int,
    chunk_overlap: int,
) -> list[Chunk]:
    """Chunk a list of loaded pages into document-scoped ``Chunk`` objects.

    Each page is split into section spans before chunking so distinct document
    sections (e.g. ``PROFESSIONAL_EXPERIENCE`` vs ``PROJECTS``) never share a
    single chunk, while the active section carries across page boundaries.
    Chunks never cross pages. Metadata on every chunk preserves all existing
    keys and adds ``section`` and ``section_heading``.
    """
    chunks: list[Chunk] = []
    index = 0
    active_section = SectionCategory.UNKNOWN
    active_heading: str | None = None
    resume_like = is_resume_like_document([page.text for page in pages])

    for page in pages:
        spans = split_into_sections(
            page.text,
            initial_section=active_section,
            initial_heading=active_heading,
            allow_resume_sections=resume_like,
        )
        for span in spans:
            active_section = span.section
            active_heading = span.heading
            for piece in chunk_text(
                span.text, chunk_size=chunk_size, chunk_overlap=chunk_overlap
            ):
                chunk_meta = {
                    **page.metadata,
                    "document_id": str(document_id),
                    "filename": filename,
                    "page_number": page.page_number,
                    "chunk_index": index,
                    "section": span.section.value,
                }
                if span.heading is not None:
                    chunk_meta["section_heading"] = span.heading
                chunks.append(
                    Chunk(
                        chunk_index=index,
                        content=piece,
                        page_number=page.page_number,
                        metadata=chunk_meta,
                    )
                )
                index += 1
    return chunks
