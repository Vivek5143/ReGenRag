"""Context building: turn retrieved chunks into LLM-readable evidence.

Chunks keep their page number (and retrieval order), so the LLM can see exactly
which page each piece of evidence came from and cite it later. The output is
deterministic: same chunks in, same context out.
"""

from __future__ import annotations

import uuid
from collections import defaultdict

from app.ingestion.sections import SECTION_DISPLAY_ORDER, SectionCategory
from app.retrieval.vector_store import RetrievedChunk

_UNKNOWN_PAGE = "unknown"
_SECTION_ORDER_INDEX = {cat.value: idx for idx, cat in enumerate(SECTION_DISPLAY_ORDER)}


def _source_line(page_number: int | None) -> str:
    """Render a ``[Source: Page N]`` marker, handling a missing page number."""
    page = page_number if page_number is not None else _UNKNOWN_PAGE
    return f"[Source: Page {page}]"


def _section_label(chunk: RetrievedChunk) -> str:
    """Return canonical section name for ``chunk``, defaulting to UNKNOWN."""
    return chunk.section or SectionCategory.UNKNOWN.value


def _section_header(section: str, heading: str | None) -> str:
    """Render a clear section header separating distinct document sections."""
    if heading and heading.strip():
        return f'[Section: {section} | Heading: "{heading.strip()}"]'
    return f"[Section: {section}]"


def _normalize_text(text: str) -> str:
    """Collapse whitespace for exact-duplicate chunk detection."""
    return " ".join(text.split())


def select_chunks(
    chunks: list[RetrievedChunk],
    *,
    deduplicate: bool = True,
    sort_by_page: bool = False,
    relevant_chunk_ids: set[uuid.UUID] | None = None,
    max_chars: int | None = None,
) -> list[RetrievedChunk]:
    """Select, deduplicate, optionally sort, and budget chunks for prompting.

    When ``relevant_chunk_ids`` is supplied and matches at least one chunk,
    only those chunks are kept (if none match, ``chunks`` is preserved so a
    valid retrieval never produces an empty context). Always keeps at least the
    first selected chunk even if it exceeds ``max_chars``.
    """
    if not chunks:
        return []

    selected = list(chunks)
    if relevant_chunk_ids:
        filtered = [chunk for chunk in selected if chunk.chunk_id in relevant_chunk_ids]
        if filtered:
            selected = filtered

    if deduplicate:
        seen: set[str] = set()
        unique: list[RetrievedChunk] = []
        for chunk in selected:
            key = _normalize_text(chunk.content)
            if key in seen:
                continue
            seen.add(key)
            unique.append(chunk)
        selected = unique

    if sort_by_page:
        selected = sorted(
            selected,
            key=lambda chunk: (chunk.page_number is None, chunk.page_number or 0, chunk.chunk_index),
        )

    if max_chars is not None and max_chars > 0:
        budgeted: list[RetrievedChunk] = []
        used = 0
        for chunk in selected:
            block_len = len(_source_line(chunk.page_number)) + 1 + len(chunk.content)
            sep_len = 2 if budgeted else 0
            if budgeted and used + sep_len + block_len > max_chars:
                break
            budgeted.append(chunk)
            used += sep_len + block_len
        selected = budgeted

    return selected


def build_context(
    chunks: list[RetrievedChunk],
    *,
    deduplicate: bool = False,
    sort_by_page: bool = False,
    relevant_chunk_ids: set[uuid.UUID] | None = None,
    max_chars: int | None = None,
    include_section_headers: bool = False,
    group_by_section: bool = False,
) -> str:
    """Format ``chunks`` into a single evidence context block.

    Each chunk becomes ``[Source: Page N]\\n<chunk text>`` and blocks are
    separated by a blank line. When ``include_section_headers=True`` or
    ``group_by_section=True``, section labels and original headings are kept
    attached to their chunks so distinct sections (e.g. ``PROJECTS`` vs
    ``PROFESSIONAL_EXPERIENCE``) are never conflated. Empty input yields an
    empty string. Default flags preserve retrieval order and exact baseline
    formatting for backward compatibility.
    """
    if not chunks:
        return ""
    if deduplicate or sort_by_page or relevant_chunk_ids or max_chars is not None:
        chunks = select_chunks(
            chunks,
            deduplicate=deduplicate,
            sort_by_page=sort_by_page,
            relevant_chunk_ids=relevant_chunk_ids,
            max_chars=max_chars,
        )

    if group_by_section:
        grouped: dict[str, list[RetrievedChunk]] = defaultdict(list)
        for chunk in chunks:
            grouped[_section_label(chunk)].append(chunk)

        ordered_sections = sorted(
            grouped.keys(),
            key=lambda name: _SECTION_ORDER_INDEX.get(name, len(_SECTION_ORDER_INDEX)),
        )
        section_blocks: list[str] = []
        for section_name in ordered_sections:
            section_chunks = grouped[section_name]
            heading = next(
                (c.section_heading for c in section_chunks if c.section_heading),
                None,
            )
            header = _section_header(section_name, heading)
            entries = [
                f"{_source_line(chunk.page_number)}\n{chunk.content}"
                for chunk in section_chunks
            ]
            section_blocks.append(f"{header}\n" + "\n\n".join(entries))
        return "\n\n".join(section_blocks)

    if include_section_headers:
        blocks: list[str] = []
        for chunk in chunks:
            section_name = _section_label(chunk)
            header = _section_header(section_name, chunk.section_heading)
            blocks.append(f"{header}\n{_source_line(chunk.page_number)}\n{chunk.content}")
        return "\n\n".join(blocks)

    blocks = [f"{_source_line(chunk.page_number)}\n{chunk.content}" for chunk in chunks]
    return "\n\n".join(blocks)
