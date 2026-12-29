# RAG Pipeline Reference

Accurate documentation of ReGenRAG's implemented RAG pipeline as of Phase 8
(distinguishing **implemented**, **partial / caveats**, and **planned** items).

---

## 1. Ingestion Pipeline (`services/ingestion_service.py`)

```text
POST /api/v1/sessions/{session_id}/documents
  → Validate active session (session_service.get_active_session)
  → Validate PDF extension & MIME type (document_service.validate_upload)
  → Stream to data/uploads/<session_id>/<document_id>.pdf with max_upload_bytes cap
  → Create Document row (UPLOADED -> PROCESSING)
  → Extract text per page via pypdf (ingestion/loader.py)
  → Normalize whitespace/text per page (ingestion/cleaner.py)
  → Reject empty/image-only PDFs (no OCR)
  → Overlapping character chunking (ingestion/chunker.py: CHUNK_SIZE=1000, CHUNK_OVERLAP=200)
  → Batch local embeddings (ingestion/embedder.py: all-MiniLM-L6-v2, 384-dim, L2-normalized)
  → Single DB transaction: replace DocumentChunks + mark Document PROCESSED
  → On any error: rollback, mark Document FAILED, raise DocumentProcessingError (500)
```

**Status:** Implemented.
**Caveats:**
- Upload validation checks extension and Content-Type, not `%PDF-` magic bytes.
- Ingestion runs synchronously inside the upload request (no background queue).
- Image-only/scanned PDFs fail intentionally (no OCR).

---

## 2. Self-Healing Query Pipeline (`services/rag_service.py`)

```text
POST /api/v1/sessions/{session_id}/query
  → Validate active session, non-blank question, >=1 PROCESSED document
  → Touch session (rolling TTL)
  → Loop: attempt = 0 .. MAX_RAG_RETRIES (default 2 => max 3 total attempts)
      1. Embed query + pgvector cosine similarity top-K (RAG_TOP_K=5)
      2. Grade retrieval:
         a. Similarity grader (threshold RETRIEVAL_SIMILARITY_THRESHOLD=0.65)
         b. LLM semantic relevance grader (1 call per chunk)
      3. Classify failure (failure_classifier.py):
         - NO_RESULTS           → hard stop, skip rewrite, controlled refusal
         - similarity PASS      → proceed to generation
         - LLM relevance PASS   → rescue similarity failure, proceed to generation
         - otherwise            → if retries left: QUERY_REWRITE → RE_RETRIEVE → continue
                                  else: RETRY_EXHAUSTED → controlled refusal
      4. Build context (retrieval/context_builder.py)
      5. Generate answer using ORIGINAL user question (generation/generator.py)
      6. Grade grounding 0.0–1.0 (evaluation/grounding.py)
         - parse OK and score >= GROUNDING_THRESHOLD (0.7) → return verified answer + sources
         - otherwise → record ANSWER_REGENERATE; if retries left:
                       CONTEXT_IMPROVEMENT → rewrite query → RE_RETRIEVE → continue
                       else: RETRY_EXHAUSTED → controlled refusal
  → Response includes answer, sources, retrieval_grading, llm_relevance,
    failure_category, rewritten_query, healed, attempts, healing_steps,
    grounding_score, retry_exhausted
```

---

## 3. Component Status Matrix

| Stage | Module(s) | Status | Notes |
| --- | --- | --- | --- |
| PDF upload & validation | `services/document_service.py`, `services/storage.py` | ✅ Implemented | Path traversal protected; empty session dir pruned on delete; magic-byte check not yet added |
| Temporary sessions & cleanup | `services/session_service.py`, `services/cleanup_service.py` | ✅ Implemented | Rolling TTL + periodic sweep every `SESSION_CLEANUP_INTERVAL_SECONDS` |
| PDF extraction & cleaning | `ingestion/loader.py`, `ingestion/cleaner.py` | ✅ Implemented | `pypdf`, text-based PDFs only |
| Chunking | `ingestion/chunker.py` | ✅ Implemented | Fixed character window + overlap preserving page numbers |
| Local embeddings | `ingestion/embedder.py` | ✅ Implemented | `all-MiniLM-L6-v2` (384-dim), lazy load, dimension check, seeded |
| Vector storage & search | `retrieval/vector_store.py` | ✅ Implemented | pgvector `<=>` cosine distance, session-scoped; no HNSW/IVFFlat index yet |
| Context building | `retrieval/context_builder.py` | ✅ Implemented | Page-annotated context blocks (`baseline_runner.py` currently joins raw content instead) |
| Similarity grading | `retrieval/similarity_grader.py` | ✅ Implemented | Deterministic threshold gating; ignores non-finite scores |
| LLM relevance grading | `retrieval/llm_grader.py`, `relevance_prompt.py` | ✅ Implemented | Uses shared `core/json_utils.py`; sequential per-chunk LLM calls |
| Failure classification | `retrieval/failure_classifier.py` | ✅ Implemented | `NO_RESULTS`, `LOW_SIMILARITY`, `LOW_LLM_RELEVANCE`, `INSUFFICIENT_EVIDENCE` |
| Query rewriting | `retrieval/query_rewriter.py`, `query_rewriter_prompt.py` | ✅ Implemented | Extracts JSON from markdown code fences; accepts unused `retrieval_grading`/`llm_relevance` args |
| Answer generation | `generation/{llm,prompt,generator}.py` | ✅ Implemented | Custom `httpx` adapters for OpenAI, Ollama, Anthropic, Gemini |
| Grounding critic | `evaluation/grounding.py`, `evaluation/prompts.py` | ✅ Implemented | Rejects `NaN`/`inf` and out-of-range scores; uses `current_query` on retry |
| Self-healing retry loop | `services/rag_service.py` | ✅ Implemented | Bounded by `MAX_RAG_RETRIES`; no fallback answer on exhaustion |
| Source attribution | `services/rag_service.py`, `api/schemas.py`, `SourcesPanel.tsx` | ✅ Implemented | `document_id`, `chunk_id`, `chunk_index`, `page_number`, `score` |
| Observability & metrics | `core/metrics.py`, `core/middleware.py`, `core/logging.py` | ✅ Implemented | In-memory latency histograms, counters, structured request logs, `X-Request-ID` |
| Offline evaluation harness | `evaluation/{baseline_runner,regenrag_runner,comparator,main}.py` | ✅ Implemented | HR@K, MRR, nDCG, recovery rate, JSON/CSV reports |
| Hybrid search (BM25 + vector) / reranking | — | 📋 Planned | Not implemented |
| Batched LLM relevance grading | — | 📋 Planned | Would cut worst-case LLM calls from ~23 to ~7 per query |
| Persistent Prometheus exporter / vector index | — | 📋 Planned | Optional Phase 8+ production hardening |
| Automated CI workflow | `.github/workflows/` | 📋 Planned | Not yet configured |

---

## 4. Known Subtle Items to Keep in Mind

1. **Worst-case LLM call count:** With `RAG_TOP_K=5` and `MAX_RAG_RETRIES=2`, a
   single query can make up to `3 × 5` relevance calls + `2` rewrites + `3`
   generations + `3` grounding calls (~23 calls).
2. **Grounding query on retry:** `rag_service.py` generates with
   `original_question` but passes `current_query` (the rewritten query) to
   `grounding.grade_grounding()`.
3. **`baseline_runner.py` context formatting:** joins `chunk.content` with
   `"\n\n"` instead of calling `context_builder.build_context()`.
