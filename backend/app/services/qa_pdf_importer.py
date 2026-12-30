"""Deterministic Q&A PDF importer for RAGAS evaluation datasets.

Extracts user-authored questions and reference answers from an uploaded PDF
with **zero LLM calls**. Reference answers are preserved verbatim — never
rewritten, summarized, or supplemented. Incomplete or malformed entries are
flagged as ``NEEDS_CORRECTION`` so the user can fix them manually before
running RAGAS evaluation.
"""

from __future__ import annotations

import re
import tempfile
import uuid
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from fastapi import UploadFile
from sqlalchemy.orm import Session as DbSession

from app.core.config import settings
from app.core.exceptions import DocumentProcessingError, DocumentValidationError
from app.core.logging import get_logger
from app.db.enums import (
    EvaluationCategory,
    QuestionGenerationStatus,
    QuestionReviewStatus,
)
from app.db.models.evaluation import EvaluationDataset, EvaluationQuestion
from app.ingestion import cleaner, loader
from app.services import document_service

logger = get_logger(__name__)

_PDF_MAGIC = b"%PDF-"

# Recognizes common user-authored Q&A prefixes without touching body text.
_QUESTION_START_RE = re.compile(
    r"^\s*(?:Q(?:uestion)?\s*(\d+)?\s*[:.)\-]|(\d+)\s*[.)]\s+(?=.*\?))(.*)$",
    re.I,
)
_ANSWER_START_RE = re.compile(
    r"^\s*(?:Reference\s+Answer|Expected\s+Answer|Correct\s+Answer|"
    r"Answer|Ref|A)\s*(?:\d+)?\s*[:.)\-]\s*(.*)$",
    re.I,
)
_CATEGORY_LINE_RE = re.compile(r"^\s*Category\s*:\s*(.+)$", re.I)
_PAGES_LINE_RE = re.compile(r"^\s*(?:Source\s+)?Pages?\s*:\s*([0-9,\s]+)$", re.I)
_CONTEXT_LINE_RE = re.compile(r"^\s*(?:Reference\s+)?Context\s*:\s*(.*)$", re.I)

_CATEGORY_ALIASES: dict[str, EvaluationCategory] = {
    "factual": EvaluationCategory.FACTUAL_EXTRACTION,
    "factual extraction": EvaluationCategory.FACTUAL_EXTRACTION,
    "factual_extraction": EvaluationCategory.FACTUAL_EXTRACTION,
    "conceptual": EvaluationCategory.CONCEPTUAL,
    "technical": EvaluationCategory.TECHNICAL,
    "multi-section": EvaluationCategory.MULTI_SECTION,
    "multi_section": EvaluationCategory.MULTI_SECTION,
    "multi section": EvaluationCategory.MULTI_SECTION,
    "numerical": EvaluationCategory.NUMERICAL,
    "comparison": EvaluationCategory.COMPARISON,
    "completeness": EvaluationCategory.COMPLETENESS,
    "reasoning": EvaluationCategory.REASONING,
    "unanswerable": EvaluationCategory.UNANSWERABLE,
}


@dataclass
class ExtractedQaEntry:
    question: str
    reference_answer: str | None = None
    reference_contexts: list[str] | None = None
    source_pages: list[int] | None = None
    category: EvaluationCategory = EvaluationCategory.FACTUAL_EXTRACTION
    needs_correction: bool = False
    note: str | None = None


@dataclass
class QaParseSummary:
    filename: str
    page_count: int
    total_extracted: int = 0
    complete_pairs: int = 0
    flagged_entries: int = 0
    warnings: list[str] = field(default_factory=list)


def _parse_category(raw: str) -> EvaluationCategory | None:
    cleaned = " ".join(raw.strip().lower().split())
    return _CATEGORY_ALIASES.get(cleaned)


def _parse_pages(raw: str) -> list[int]:
    pages: list[int] = []
    for part in raw.split(","):
        part = part.strip()
        if part.isdigit():
            val = int(part)
            if val >= 1 and val not in pages:
                pages.append(val)
    return sorted(pages)


def _read_and_validate_pdf_bytes(file: UploadFile) -> bytes:
    document_service.validate_upload(file.filename, file.content_type)
    max_bytes = settings.max_upload_bytes
    chunks: list[bytes] = []
    size = 0
    first = True
    while True:
        chunk = file.file.read(64 * 1024)
        if not chunk:
            break
        if first:
            first = False
            if not chunk.startswith(_PDF_MAGIC):
                raise DocumentValidationError("Uploaded file is not a valid PDF.")
        size += len(chunk)
        if size > max_bytes:
            raise DocumentValidationError("File exceeds the maximum allowed size.")
        chunks.append(chunk)
    if size == 0:
        raise DocumentValidationError("Uploaded file is not a valid PDF.")
    return b"".join(chunks)


def parse_qa_pages(pages: list[loader.LoadedPage]) -> tuple[list[ExtractedQaEntry], list[str]]:
    """Parse Q&A pairs deterministically from cleaned PDF pages.

    Preserves multi-line questions and multi-line reference answers verbatim.
    Never invents missing answers — flags incomplete entries for manual review.
    """
    entries: list[ExtractedQaEntry] = []
    warnings: list[str] = []

    current_q_lines: list[str] = []
    current_a_lines: list[str] = []
    current_ctx_lines: list[str] = []
    current_cat: EvaluationCategory = EvaluationCategory.FACTUAL_EXTRACTION
    current_explicit_pages: list[int] = []
    current_pdf_pages: set[int] = set()
    mode: str | None = None  # "q" | "a" | "ctx" | None

    def flush() -> None:
        nonlocal current_q_lines, current_a_lines, current_ctx_lines
        nonlocal current_cat, current_explicit_pages, current_pdf_pages, mode
        q_text = "\n".join(line for line in current_q_lines).strip()
        a_text = "\n".join(line for line in current_a_lines).strip()
        ctx_text = "\n".join(line for line in current_ctx_lines).strip()

        if q_text or a_text:
            pages_list = current_explicit_pages or sorted(current_pdf_pages) or None
            if q_text and a_text:
                entries.append(
                    ExtractedQaEntry(
                        question=q_text,
                        reference_answer=a_text,
                        reference_contexts=[ctx_text] if ctx_text else None,
                        source_pages=pages_list,
                        category=current_cat,
                        needs_correction=False,
                    )
                )
            elif q_text and not a_text:
                entries.append(
                    ExtractedQaEntry(
                        question=q_text,
                        reference_answer=None,
                        reference_contexts=[ctx_text] if ctx_text else None,
                        source_pages=pages_list,
                        category=current_cat,
                        needs_correction=True,
                        note="Missing reference answer in uploaded PDF — please enter manually before evaluation.",
                    )
                )
            else:
                warnings.append(
                    f"Orphan answer text without a preceding question was flagged (page {sorted(current_pdf_pages)})."
                )
                entries.append(
                    ExtractedQaEntry(
                        question="[Missing question — please edit]",
                        reference_answer=a_text,
                        reference_contexts=[ctx_text] if ctx_text else None,
                        source_pages=pages_list,
                        category=current_cat,
                        needs_correction=True,
                        note="Found an answer block without a matching question marker — please verify manually.",
                    )
                )

        current_q_lines = []
        current_a_lines = []
        current_ctx_lines = []
        current_cat = EvaluationCategory.FACTUAL_EXTRACTION
        current_explicit_pages = []
        current_pdf_pages = set()
        mode = None

    for page in pages:
        cleaned = cleaner.clean_text(page.text)
        if not cleaned:
            continue
        for raw_line in cleaned.split("\n"):
            line = raw_line.strip()
            if not line:
                continue

            q_match = _QUESTION_START_RE.match(line)
            if q_match:
                if current_q_lines or current_a_lines:
                    flush()
                mode = "q"
                body = (q_match.group(3) or "").strip()
                if body:
                    current_q_lines.append(body)
                current_pdf_pages.add(page.page_number)
                continue

            a_match = _ANSWER_START_RE.match(line)
            if a_match:
                if mode is None and not current_q_lines:
                    # Orphan answer line — capture cleanly so nothing is silently lost.
                    mode = "a"
                else:
                    mode = "a"
                body = (a_match.group(1) or "").strip()
                if body:
                    current_a_lines.append(body)
                current_pdf_pages.add(page.page_number)
                continue

            cat_match = _CATEGORY_LINE_RE.match(line)
            if cat_match and (current_q_lines or current_a_lines):
                parsed_cat = _parse_category(cat_match.group(1))
                if parsed_cat is not None:
                    current_cat = parsed_cat
                else:
                    warnings.append(f"Unrecognized category '{cat_match.group(1).strip()}' defaulted to FACTUAL_EXTRACTION.")
                continue

            pages_match = _PAGES_LINE_RE.match(line)
            if pages_match and (current_q_lines or current_a_lines):
                current_explicit_pages = _parse_pages(pages_match.group(1))
                continue

            ctx_match = _CONTEXT_LINE_RE.match(line)
            if ctx_match and (current_q_lines or current_a_lines):
                mode = "ctx"
                body = (ctx_match.group(1) or "").strip()
                if body:
                    current_ctx_lines.append(body)
                continue

            if mode == "q":
                current_q_lines.append(line)
                current_pdf_pages.add(page.page_number)
            elif mode == "a":
                current_a_lines.append(line)
                current_pdf_pages.add(page.page_number)
            elif mode == "ctx":
                current_ctx_lines.append(line)
                current_pdf_pages.add(page.page_number)

    flush()
    if not entries:
        warnings.append(
            "No Q:/A: or numbered question-and-answer blocks were detected. "
            "Use markers like 'Q1: ...' / 'A1: ...' or add questions manually."
        )
    return entries, warnings


def import_qa_pdf_dataset(
    db: DbSession,
    *,
    file: UploadFile,
    name: str | None = None,
    description: str | None = None,
    target_session_id: uuid.UUID | None = None,
    target_document_id: uuid.UUID | None = None,
) -> tuple[EvaluationDataset, dict[str, Any]]:
    """Extract user-authored Q&A pairs from a PDF and persist a new dataset.

    Zero LLM calls are made; reference answers come verbatim from the PDF.
    """
    filename = file.filename or "qa_dataset.pdf"
    pdf_bytes = _read_and_validate_pdf_bytes(file)

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(pdf_bytes)
        tmp_path = Path(tmp.name)

    try:
        pages = loader.load_document(tmp_path, source=filename)
    finally:
        tmp_path.unlink(missing_ok=True)

    if not any(cleaner.clean_text(p.text) for p in pages):
        raise DocumentProcessingError(f"PDF '{filename}' contains no extractable text.")

    entries, warnings = parse_qa_pages(pages)
    complete = sum(1 for e in entries if not e.needs_correction)
    flagged = sum(1 for e in entries if e.needs_correction)

    ds_name = (name or "").strip() or f"{Path(filename).stem} Q&A Dataset"
    dataset = EvaluationDataset(
        owner_id=db.info.get("owner_id"),
        name=ds_name,
        description=description,
        session_id=target_session_id,
        document_id=target_document_id,
        source_filename=filename,
    )
    db.add(dataset)
    db.flush()

    for entry in entries:
        db.add(
            EvaluationQuestion(
                dataset_id=dataset.id,
                question=entry.question,
                reference_answer=entry.reference_answer,
                reference_contexts=entry.reference_contexts,
                document_id=target_document_id,
                session_id=target_session_id,
                source_pages=entry.source_pages,
                category=entry.category,
                is_ai_generated=False,
                generation_status=QuestionGenerationStatus.MANUAL,
                review_status=(
                    QuestionReviewStatus.NEEDS_CORRECTION
                    if entry.needs_correction
                    else QuestionReviewStatus.PENDING_REVIEW
                ),
                reviewer_notes=entry.note,
            )
        )

    db.commit()
    db.refresh(dataset)

    summary = QaParseSummary(
        filename=filename,
        page_count=len(pages),
        total_extracted=len(entries),
        complete_pairs=complete,
        flagged_entries=flagged,
        warnings=warnings,
    )
    logger.info(
        "qa pdf imported dataset_id=%s filename=%s total=%d complete=%d flagged=%d",
        dataset.id,
        filename,
        summary.total_extracted,
        summary.complete_pairs,
        summary.flagged_entries,
    )
    return dataset, {
        "filename": summary.filename,
        "page_count": summary.page_count,
        "total_extracted": summary.total_extracted,
        "complete_pairs": summary.complete_pairs,
        "flagged_entries": summary.flagged_entries,
        "warnings": summary.warnings,
    }
