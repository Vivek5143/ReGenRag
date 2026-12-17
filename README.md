# ReGenRAG

**Self-healing Retrieval-Augmented Generation for reliable, evidence-grounded document intelligence.**

> **Phase 8 — UI and reliability work in progress**
> See [Current project status](#current-project-status).

## What is ReGenRAG?

ReGenRAG lets users open a temporary document session, upload PDFs, and ask
questions about them. The system retrieves evidence from the uploaded documents
and generates answers grounded strictly in that evidence. Its defining feature
is **self-healing**: when retrieval or generation quality is poor, it rewrites
the query and retries — and it **refuses to answer** when sufficient evidence
cannot be found.

Uploaded documents are **session-scoped and ephemeral**: when a session ends or
expires, the uploaded PDFs, extracted chunks, and associated embeddings are
removed.

## Problem statement

Vanilla RAG systems hallucinate when retrieval is weak, return answers not
supported by the sources, and silently answer questions the document set cannot
answer. ReGenRAG addresses this by:

1. **Evaluating retrieval quality** before generating an answer.
2. **Rewriting queries** when retrieval is poor.
3. **Critiquing answers** for grounding in the retrieved evidence.
4. **Retrying** failed retrieval/generation attempts within limits.
5. **Refusing to answer** when sufficient evidence cannot be found — instead of
   guessing.

## Planned architecture

```text
React + Vite UI
   |  (REST)
   v
FastAPI          ->  services (session lifecycle)
   |                    |
   |                    +-- Ingestion  (load -> chunk -> embed)   [future]
   |                    +-- Retrieval  (vector store, retriever)  [future]
   |                    +-- Generation (grounded LLM answers)     [future]
   |                    +-- Evaluation (retrieval/answer metrics) [future]
   +-- PostgreSQL + pgvector (sessions, chunks, embeddings)
   +-- LangGraph self-healing workflow (rewrite -> retrieve -> grade
       -> generate -> critique, with retries)                     [future]
```

See [docs/architecture.md](docs/architecture.md) for the full architecture.

## Technology stack

| Area            | Technology                                             |
| --------------- | ------------------------------------------------------ |
| Backend         | Python 3.11+, FastAPI, Pydantic / pydantic-settings, SQLAlchemy, Alembic |
| AI / RAG        | LangChain, LangGraph, Sentence Transformers / HuggingFace embeddings, configurable LLM provider, PostgreSQL + pgvector |
| Frontend        | React, TypeScript, Vite                                |
| Testing         | Pytest                                                 |
| Infrastructure  | Docker, Docker Compose                                 |

## Repository structure

```text
regenrag/
├── backend/            # FastAPI application
│   ├── app/
│   │   ├── main.py         # app factory + router wiring
│   │   ├── api/routes/     # HTTP endpoints (health)
│   │   ├── core/           # environment-driven settings
│   │   ├── db/             # SQLAlchemy engine + Session model
│   │   ├── ingestion/      # load/chunk/embed
│   │   ├── retrieval/      # vector store/retriever
│   │   ├── generation/     # grounded answers
│   │   ├── graph/          # [placeholder] LangGraph state/nodes/workflow
│   │   ├── evaluation/     # metrics/evaluator
│   │   └── services/       # session lifecycle service
│   ├── tests/              # pytest suite (unit + integration)
│   ├── alembic/            # migration tooling (adopted later)
│   ├── requirements.txt
│   └── .env.example
├── frontend/           # React + TypeScript + Vite
│   └── src/                # App shell + health/status placeholder
├── data/
│   ├── uploads/            # session-scoped uploaded PDFs (git-ignored)
│   ├── processed/          # extracted artifacts (git-ignored)
│   └── evaluation/         # evaluation results (git-ignored)
├── docs/
│   ├── architecture.md
│   └── development.md
├── docker-compose.yml
├── .gitignore
└── README.md
```

## Development roadmap

| Phase | Scope |
| ----- | ----- |
| **Phase 0** | **Foundation** — app shell, config, DB foundation, health endpoint, placeholder modules, minimal UI, Docker. ✅ |
| **Phase 1** | **Database & session infrastructure** — PostgreSQL, ORM models (sessions/documents/chunks), Alembic migrations, pgvector schema, upload API, cleanup lifecycle, minimal UI. ✅ |
| **Phase 2** | **Ingestion: PDF loading, chunking, embeddings, pgvector storage** ✅ |
| **Phase 3** | **Retrieval + generation: vector search, grounded answers, refusal** ✅ |
| **Phase 4** | **Retrieval grading: similarity + LLM relevance, failure classification, query rewriting** ✅ |
| **Phase 5** | **Answer generation + grounding critic: LLM-based faithfulness evaluation** ✅ |
| **Phase 6** | **Self-healing / retry loop: bounded recovery from retrieval & grounding failures** ✅ |
| **Phase 7** | **Evaluation: retrieval/answer metrics, offline evaluation harness** ✅ |
| Phase 8 | Full frontend: upload/list, chat, self-healing trace, sources/evidence |

## Local setup

### Prerequisites

- Python 3.11+ (3.10 works for the current foundation)
- Node.js 18+
- PostgreSQL (16+) with the pgvector extension installed
- (Optional) Docker + Docker Compose for the full stack

### Backend

The backend requires a PostgreSQL database. Set it up once, then configure env.

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate   |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

cp .env.example .env        # then set DATABASE_URL (and optionally TEST_DATABASE_URL)
alembic upgrade head        # create the schema (sessions, documents, chunks)

uvicorn app.main:app --reload --port 8000
# -> http://127.0.0.1:8000/ready  => {"status":"ok","service":"ReGenRAG","database":"connected"}
```

API endpoints (Phase 1):

```text
POST   /api/v1/sessions                        create a session
GET    /api/v1/sessions/{id}                    session metadata
DELETE /api/v1/sessions/{id}                   close a session + cleanup
POST   /api/v1/sessions/{id}/documents         upload a PDF
GET    /api/v1/sessions/{id}/documents         list session documents
```

Run tests (require PostgreSQL; no LLM keys, no embedding downloads, no network):

```bash
cd backend
python -m pytest
```

Tests use an isolated test database derived from `DATABASE_URL` (e.g.
`regenrag` → `regenrag_test`), which is created automatically if missing.
Override with `TEST_DATABASE_URL` in `.env`.

### Frontend

```bash
cd frontend
npm install
npm run dev
# -> http://localhost:5173
```

Vite connects directly to `http://127.0.0.1:8000` in development. Set
`VITE_API_BASE_URL` in `frontend/.env` to override the API origin before
starting Vite or building. Production defaults to the frontend origin.
`npm run build` produces a production build in `frontend/dist/`.

### Full stack with Docker

```bash
docker compose up --build
# backend  -> http://127.0.0.1:8000
# frontend -> http://localhost:5173
# postgres -> localhost:5432 (user/pass/db: regenrag)
```

## Current project status

- **Phase 1 — Database & temporary document session infrastructure.** ✅
- **Phase 2 — PDF ingestion & vectorization.** ✅
- **Phase 3 — Retrieval + baseline RAG.** ✅
- **Phase 4 — Retrieval grading.** ✅
- **Phase 5 — Answer generation + grounding critic.** ✅
- **Phase 6 — Self-healing / retry loop.** ✅
- **Phase 7 — Evaluation: retrieval/answer metrics, offline evaluation harness.** ✅

The following are in place:
  - PostgreSQL connection via SQLAlchemy (pooled, lazy engine) and a
    `get_db` dependency.
  - ORM models: `Session`, `Document`, `DocumentChunk` with UUID ids, UTC
    timestamps, status enums, and cascading relationships
    (`Session 1─* Document 1─* DocumentChunk`).
  - A pgvector `embedding` column prepared on `document_chunks` (configurable
    dimension via `EMBEDDING_DIMENSION`); embeddings generated during ingestion.
  - Alembic migrations — initial revision `0001` creates the three tables and
    enables the `vector` extension.
  - Session lifecycle service: create / get / touch (rolling expiry) / close /
    expire — with TTL from `SESSION_TTL_MINUTES`.
  - Document upload service with safe, server-generated, session-scoped
    filenames (`<session>/<document>.pdf`), PDF + MIME + size validation, and
    path-traversal protection.
  - **End Session** removes uploaded files, documents and chunks immediately.
    The API also sweeps expired sessions every 60 seconds, including overdue
    sessions from previous runs. Set `SESSION_CLEANUP_INTERVAL_SECONDS=0`
    to disable the periodic sweep when operating an external scheduler.
  - PDF ingestion pipeline: load → chunk → embed → store in pgvector.
  - Vector retrieval with cosine similarity search and configurable top-k.
  - Retrieval grading: deterministic similarity gating + LLM-based relevance grading.
  - Failure classification: NO_RESULTS, LOW_SIMILARITY, LOW_LLM_RELEVANCE, INSUFFICIENT_EVIDENCE.
  - Query rewriting for retrieval improvement.
  - Answer generation with grounded prompts.
  - Grounding evaluation (Phase 5): LLM judge scores answer faithfulness 0.0–1.0.
  - Self-healing retry loop (Phase 6): bounded retries (configurable via `MAX_RAG_RETRIES`),
    retrieval failure recovery via query rewrite + re-retrieve,
    grounding failure recovery via context improvement + re-retrieve,
    healing metadata in API response (healed, attempts, healing_steps, grounding_score, retry_exhausted).
  - API endpoints for sessions, document upload, and query under `/api/v1`,
    returning structured Pydantic models that never expose internal storage paths.
  - `GET /health` reports liveness. `GET /ready` checks database connectivity.
    `GET /metrics` returns per-process HTTP and RAG timing summaries, actual
    retries, successful recoveries and counts of failed grading attempts.
  - The React UI supports PDF uploads, queries, citations and recovery traces.
  - A test suite that runs against an isolated PostgreSQL test database with
    **no** LLM keys, **no** embedding downloads, and **no** network access.
  - Docker Compose with frontend, backend, and a pgvector-ready PostgreSQL.
  - **Evaluation harness (Phase 7)**: dataset loader, baseline runner, ReGenRAG runner,
    metrics wrapper, comparator with recovery analysis, JSON/CSV report generation,
    CLI entry point, and comprehensive unit tests.

---

## Phase 7 — Evaluation ✅

Phase 7 implements a quantitative offline evaluation harness that compares the
Baseline RAG (Phase 3) against ReGenRAG (Phase 6) on a labelled dataset.

### Evaluation Architecture

```
Baseline RAG                           ReGenRAG
─────────────                           ────────
Query                                   Query
  ↓                                       ↓
Embed Query                            Embed Query
  ↓                                       ↓
Top-K Retrieval                        Retrieve
  ↓                                       ↓
Context                                Similarity Grading
  ↓                                       ↓
LLM                                     LLM Relevance Grading
  ↓                                       ↓
Answer                                 Sufficient?
                                        ├─ Yes → Generate → Grounding Critic
                                        └─ No  → Rewrite → Re-retrieve → Retry
                                                   ↓
                                           bounded by MAX_RAG_RETRIES
```

### Running Evaluation

Upload the evaluation PDF to a new session and copy its full UUID from the
Create Session network response. Replace `SESSION_UUID` below. Both pipelines
use the configured LLM. The bundled cases expect `ARATI_DHURI.pdf` and the
evidence phrases in `data/evaluation/cases.json`. For your own PDF, adapt the
queries, source filenames and labels to the actual text.

From the repository root:
```bash
python -m backend.app.evaluation.main --dataset data/evaluation/cases.json --session-id SESSION_UUID --out results/
```

From the backend directory:
```bash
cd backend
python -m app.evaluation.main --dataset ../data/evaluation/cases.json --session-id SESSION_UUID --out ../results/
```

Generate a sample dataset:
```bash
python -m backend.app.evaluation.main --dataset data/evaluation/sample.json --out results/ --create-sample
```

### Output

The evaluation produces two files in the output directory:

```
results/
├── evaluation_report.json
└── evaluation_report.csv
```

#### JSON Report Structure

```json
{
  "run_metadata": {
    "timestamp": "2026-10-06T15:14:00.669941Z",
    "total_cases": 6,
    "config": {
      "rag_top_k": 5,
      "max_rag_retries": 2,
      "retrieval_similarity_threshold": 0.65,
      "grounding_threshold": 0.7,
      "embedding_model": "all-MiniLM-L6-v2",
      "llm_provider": "gemini",
      "llm_model": "gemini-3.5-flash-lite"
    }
  },
  "aggregate_metrics": {
    "total_cases": 6,
    "baseline": {
      "hit_rate": 0.5,
      "mrr": 0.4,
      "ndcg": 0.6,
      "avg_grounding": 0.0,
      "failure_rate": 0.3
    },
    "regenrag": {
      "hit_rate": 0.8,
      "mrr": 0.7,
      "ndcg": 0.75,
      "avg_grounding": 0.85,
      "failure_rate": 0.1
    },
    "comparison": {
      "improved_cases": 4,
      "unchanged_cases": 1,
      "regressed_cases": 1
    }
  },
  "recovery_analysis": {
    "requires_recovery_count": 2,
    "successfully_recovered_count": 2,
    "recovery_rate": 1.0,
    "retry_rate": 0.33,
    "query_rewrite_rate": 0.33,
    "average_attempts": 1.33
  },
  "per_case_comparisons": [
    {
      "case_id": "case-001",
      "query": "What is the main topic...",
      "status": "Improved",
      "baseline_hit_rate": 0.0,
      "regen_hit_rate": 1.0,
      "regen_rewritten": true,
      "regen_attempts": 2,
      ...
    }
  ]
}
```

#### CSV Report

The CSV contains one row per case with columns:
- `case_id`, `query`, `status`
- `baseline_hr`, `regen_hr`, `baseline_mrr`, `regen_mrr`, `baseline_ndcg`, `regen_ndcg`
- `regen_rewritten`, `regen_attempts`, `regen_failure`

### Metrics

| Metric | Description |
|--------|-------------|
| **Hit Rate@K** | Binary: 1 if at least one relevant chunk in top-K, else 0 |
| **MRR** | Mean Reciprocal Rank: 1/r where r is rank of first relevant chunk |
| **nDCG** | Normalized Discounted Cumulative Gain with binary relevance |
| **Grounding** | LLM-based faithfulness score [0, 1] (ReGenRAG only) |
| **Recovery Rate** | Cases recovered / cases requiring recovery |
| **Retry Rate** | Percentage of cases requiring >1 attempt |
| **Query Rewrite Rate** | Percentage of cases where query was rewritten |
| **Average Attempts** | Mean total retrieval/generation attempts per query |

### Offline Testing

All unit tests use the existing fake/mock LLM and embedding fixtures. They do **not**
require real Gemini, Ollama, or embedding services and run with no network access.

```bash
cd backend
python -m pytest tests/evaluation -v
```

### Evaluation Dataset

The evaluation dataset (`data/evaluation/cases.json`) contains cases across categories:
- A: Successful retrieval
- B: Partial retrieval
- C: Complex multi-hop
- D: Specific fact lookup
- E: Irrelevant query (no relevant chunks)
- F: Grounding failure / recovery case

Each case needs a unique `id`. An explicit `session_id` takes precedence over
`--session-id`. Older cases can use their UUID-shaped `id` as the session ID.
Use `relevant_chunk_ids` for known chunk UUIDs or `relevant_phrases` for
re-uploaded documents. Each phrase must occur in a processed chunk after
case and whitespace normalization. The union of matching chunks supplies
the retrieval labels. An empty list marks a question with no expected evidence.
Replace generated sample UUIDs with your actual labels before evaluation.

---

## Phase 6 — Self-Healing / Retry Loop ✅

Phase 6 implements a bounded self-healing RAG loop:

```text
User Query
    ↓
Retrieve
    ↓
Similarity Grading
    ↓
LLM Relevance Grading
    ↓
Sufficient Retrieval?
    ├── Yes → Generate Answer
    └── No  → Rewrite Query → Re-retrieve → Retry
                                      ↓
                              bounded by MAX_RAG_RETRIES
```

### Key Architectural Decisions

- `MAX_RAG_RETRIES=2` (configurable via `MAX_RAG_RETRIES` in `.env`)
- Maximum total attempts = 3 (initial + 2 retries)
- A relevant chunk identified by the LLM can qualify evidence below the similarity threshold.
- Each Gemini call gets one shared retry for a read timeout, protocol disconnect,
  or HTTP 503 without a provider-specified `Retry-After` delay.
  Set `GEMINI_READ_TIMEOUT_SECONDS` in `backend/.env` to adjust the wait between
  response reads (default 90 seconds per attempt). A retry can incur another
  provider charge. It does not consume a RAG retry or repeat retrieval.
- `NO_RESULTS` is handled as a controlled failure.
- **No fallback answer generation** is allowed when retrieval remains insufficient.
- The **original user question** is used for final answer generation.
- Query rewriting is performed when retrieval is insufficient.
- Re-retrieval uses the rewritten query.
- The API returns a generated answer only after it passes grounding. Failed recovery returns a refusal.

### Phase 6 Healing Actions

| Action | Description |
|--------|-------------|
| `QUERY_REWRITE` | Retrieval was insufficient; rewrite the query for better retrieval |
| `RE_RETRIEVE` | Execute retrieval again using the rewritten query |
| `CONTEXT_IMPROVEMENT` | Grounding failed; improve retrieval context via query rewrite |
| `ANSWER_REGENERATE` | Answer was generated but failed grounding evaluation |
| `RETRY_EXHAUSTED` | Maximum retries reached without recovery |

### Retrieval Gate Verification

The retrieval gate was manually verified. Important verified behavior:

```text
Similarity PASS → generation allowed
Similarity FAIL + LLM relevance PASS → generation allowed
Similarity FAIL + LLM relevance FAIL → recovery attempted when chunks exist
Max retries reached → no fallback generation
```

### Query Rewriter Fix

During manual verification, a bug was discovered and fixed in Phase 6:

- **Problem:** LLM query rewrites could be returned as JSON wrapped inside Markdown code fences (`````json ... `````).
- **Impact:** The parser previously passed the entire code-fence wrapper into retrieval instead of the extracted query string.
- **Fix:** The parser in `query_rewriter.py` was updated to detect and extract JSON from Markdown code fences, then use only the `rewritten_query` field.
- **Regression tests added for:**
  - JSON inside Markdown code fences
  - Bare JSON (no fences)
  - Plain-text responses

### Tests

Latest verified results:

```text
Phase 6 RAG Service Tests: 23/23 passed
Query Rewriter Tests:       6/6 passed
Retriever Tests:            9/9 passed
Full Test Suite:          283 passed, 4 failed
```

**The 4 full-suite failures are pre-existing baseline failures** and were unchanged by Phase 6 or 7:

- `test_returns_llm_response_unchanged`
- `test_chunks_and_embeddings_persisted`
- `test_existing_providers_still_selected`
- `test_gemini_non_2xx_surfaces_sanitized_google_error`

### Real End-to-End Manual Verification

A successful manual recovery test was performed using `ARATI_DHURI.pdf`.

**Test query:**
```text
Tell me about the professional summary
```

**Observed recovery:**

```text
Attempt 0
Similarity: FAIL (0/3)
LLM relevance: 1/3
        ↓
Query Rewrite

Attempt 1
Similarity: FAIL (0/3)
LLM relevance: 1/3
        ↓
Query Rewrite

Attempt 2
Similarity: PASS (1/3)
LLM relevance: PASS (3/3)
        ↓
Answer generated successfully
```

**Final rewritten query:**
```text
Arati Dhuri Billing and Purchase Executive professional summary experience skills
```

The API successfully generated the final answer after retrieval recovery, demonstrating that Phase 6 was not only unit-tested but also manually verified through the real PDF → retrieval → grading → rewrite → re-retrieval → generation pipeline.

---

## Development roadmap

| Phase | Scope |
| ----- | ----- |
| **Phase 0** | **Foundation** — app shell, config, DB foundation, health endpoint, placeholder modules, minimal UI, Docker. ✅ |
| **Phase 1** | **Database & session infrastructure** — PostgreSQL, ORM models (sessions/documents/chunks), Alembic migrations, pgvector schema, upload API, cleanup lifecycle, minimal UI. ✅ |
| **Phase 2** | **Ingestion: PDF loading, chunking, embeddings, pgvector storage** ✅ |
| **Phase 3** | **Retrieval + generation: vector search, grounded answers, refusal** ✅ |
| **Phase 4** | **Retrieval grading: similarity + LLM relevance, failure classification, query rewriting** ✅ |
| **Phase 5** | **Answer generation + grounding critic: LLM-based faithfulness evaluation** ✅ |
| **Phase 6** | **Self-healing / retry loop: bounded recovery from retrieval & grounding failures** ✅ |
| **Phase 7** | **Evaluation: retrieval/answer metrics, offline evaluation harness** ✅ |
| Phase 8 | Full frontend: upload/list, chat, self-healing trace, sources/evidence |

---

## License

See [LICENSE](LICENSE).
