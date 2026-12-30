"""Entry point for Phase 7 evaluation.

Usage:
    # From the repository root (the original command the user tried)
    python -m backend.app.evaluation.main --dataset data/evaluation/cases.json --session-id UUID --out results/

    # From the backend directory (the alternative form)
    cd backend
    python -m app.evaluation.main --dataset ../data/evaluation/cases.json --session-id UUID --out ../results/

The script loads the JSON dataset, runs the baseline and ReGenRAG runners
against a database session, compares the results, and writes a JSON/CSV report.
"""

import argparse
import sys
import uuid
from datetime import datetime
from pathlib import Path

from sqlalchemy import select
from sqlalchemy.exc import SQLAlchemyError
from sqlalchemy.orm import Session as DbSession

from app.core.config import settings
from app.core.exceptions import ReGenRAGError
from app.db.database import get_session_local
from app.db.enums import DocumentStatus
from app.db.models.document import Document
from app.db.models.document_chunk import DocumentChunk
from app.evaluation.baseline_runner import run_baseline
from app.evaluation.comparator import EvaluationReport, compare_runs, save_report
from app.evaluation.dataset import create_sample_dataset, load_cases
from app.evaluation.model import EvalCase
from app.evaluation.regenrag_runner import run_regenrag
from app.evaluation.result import EvalRunResult
from app.generation.llm import configured_models
from app.services import session_service


def _prepare_cases(
    db: DbSession, cases: list[EvalCase], session_id: uuid.UUID | None
) -> list[EvalCase]:
    """Resolve all labels against the selected sessions before calling either model."""
    if not cases or len({case.id for case in cases}) != len(cases):
        raise ValueError("Supply a non-empty dataset with unique case IDs.")

    prepared = []
    for case in cases:
        target = case.session_id or session_id or case.resolve_session_id()
        session_service.get_active_session(db, target)
        query = (
            select(DocumentChunk.id, DocumentChunk.content)
            .join(Document, DocumentChunk.document_id == Document.id)
            .where(
                Document.session_id == target,
                Document.status == DocumentStatus.PROCESSED,
                DocumentChunk.embedding.is_not(None),
            )
        )
        ids = case.relevant_chunk_ids
        if ids is None and case.relevant_phrases is None:
            raise ValueError(
                f"Case {case.id} needs evidence labels. Use relevant_chunk_ids=[] for no evidence."
            )
        if case.relevant_phrases:
            if ids:
                raise ValueError(f"Case {case.id} has both phrase and UUID labels.")
            source = (case.metadata or {}).get("source_doc")
            if source:
                query = query.where(Document.filename == source)
            chunks = {
                key: " ".join(text.casefold().split()) for key, text in db.execute(query)
            }
            matches = set()
            for phrase in case.relevant_phrases:
                anchor = " ".join(phrase.casefold().split())
                found = {key for key, text in chunks.items() if anchor and anchor in text}
                if not found:
                    raise ValueError(f"Case {case.id} has an unmatched evidence phrase. Check the PDF and labels.")
                matches.update(found)
            ids = sorted(matches)
        else:
            available = set(db.scalars(query.with_only_columns(DocumentChunk.id)))
            if not available:
                raise ValueError(f"Case {case.id} needs a session with processed documents.")
            if not set(ids or []).issubset(available):
                raise ValueError(f"Case {case.id} references chunks outside the selected session.")
        prepared.append(case.model_copy(update={"session_id": target, "relevant_chunk_ids": ids}))
    return prepared


def _run_evaluation(
    cases: list[EvalCase],
    *,
    db_session: DbSession,
    session_id: uuid.UUID | None = None,
    metadata: dict | None = None,
) -> EvaluationReport:
    """An execution failure must never be scored as a retrieval miss."""
    prepared = _prepare_cases(db_session, cases, session_id)
    # Release the validation locks before running the two pipelines.
    db_session.commit()
    baseline_results = []
    regen_results = []
    for case in prepared:
        baseline_results.append(run_baseline(db_session, case))
        regen_results.append(run_regenrag(db_session, case))

    baseline_run = EvalRunResult(results=baseline_results)
    regen_run = EvalRunResult(results=regen_results)

    run_metadata = {
        "timestamp": datetime.utcnow().isoformat() + "Z",
        "total_cases": len(cases),
        "config": {
            "rag_top_k": settings.rag_top_k,
            "max_rag_retries": settings.max_rag_retries,
            "retrieval_similarity_threshold": settings.retrieval_similarity_threshold,
            "grounding_threshold": settings.grounding_threshold,
            "embedding_model": settings.embedding_model,
            "llm_provider": settings.llm_provider,
            "llm_model": configured_models()["generation"],
            "llm_models": configured_models(),
        },
        **(metadata or {}),
    }

    return compare_runs(baseline_run, regen_run, metadata=run_metadata)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Run Phase 7 evaluation: compare Baseline RAG vs ReGenRAG",
        formatter_class=argparse.ArgumentDefaultsHelpFormatter,
    )
    parser.add_argument(
        "--dataset",
        type=Path,
        required=True,
        help="Path to JSON file with evaluation cases",
    )
    parser.add_argument(
        "--out",
        type=Path,
        required=True,
        help="Directory where the evaluation report will be written",
    )
    parser.add_argument(
        "--create-sample",
        action="store_true",
        help="Generate a minimal sample dataset at --dataset path and exit",
    )
    parser.add_argument(
        "--session-id", type=uuid.UUID, help="Default processed session UUID for cases without session_id"
    )
    args = parser.parse_args(argv)

    if args.create_sample:
        create_sample_dataset(args.dataset)
        print(f"Sample dataset written to {args.dataset}")
        return 0

    try:
        cases = load_cases(args.dataset)
        session_factory = get_session_local()
        with session_factory() as db:
            report = _run_evaluation(cases, db_session=db, session_id=args.session_id)
    except (ValueError, RuntimeError) as exc:
        parser.error(str(exc))
    except (ReGenRAGError, SQLAlchemyError) as exc:
        parser.error(f"Evaluation failed ({type(exc).__name__}). Check the session, database and provider.")

    json_path, csv_path = save_report(report, args.out)
    print(f"Evaluation report written to:")
    print(f"  JSON: {json_path}")
    print(f"  CSV:  {csv_path}")

    # Print a summary to stdout
    agg = report.aggregate_metrics
    print("\n=== Phase 7 Evaluation Summary ===")
    print(f"Total cases: {agg['total_cases']}")
    print(f"Baseline HR@K: {agg['baseline']['hit_rate']:.3f}")
    print(f"ReGenRAG HR@K: {agg['regenrag']['hit_rate']:.3f}")
    print(f"Baseline MRR:  {agg['baseline']['mrr']:.3f}")
    print(f"ReGenRAG MRR:  {agg['regenrag']['mrr']:.3f}")
    print(f"Baseline nDCG: {agg['baseline']['ndcg']:.3f}")
    print(f"ReGenRAG nDCG: {agg['regenrag']['ndcg']:.3f}")
    print(f"Improved:      {agg['comparison']['improved_cases']}")
    print(f"Unchanged:     {agg['comparison']['unchanged_cases']}")
    print(f"Regressed:     {agg['comparison']['regressed_cases']}")
    rec = report.recovery_analysis
    print(f"\nRecovery rate:     {rec['recovery_rate']:.1%}")
    print(f"Retry rate:        {rec['retry_rate']:.1%}")
    print(f"Query rewrite rate: {rec['query_rewrite_rate']:.1%}")
    print(f"Avg attempts:      {rec['average_attempts']:.2f}")

    return 0


if __name__ == "__main__":
    sys.exit(main())
