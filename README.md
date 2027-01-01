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

## Architecture

```text
React + Vite UI (frontend/)
   |  (REST / JSON)
   v
FastAPI (backend/app/main.py)
   +-- Middleware: X-Request-ID, timing, structured logging, CORS
   +-- Global domain exception handlers (standardized JSON error envelope)
   +-- Observability: /health (liveness), /ready (DB readiness), /metrics (JSON)
   +-- /api/v1/{sessions, documents, query}
          |
          +-- Ingestion:  loader -> cleaner -> chunker -> local embeddings -> pgvector
          +-- Self-healing RAG loop (services/rag_service.py):
          |     retrieve -> similarity + LLM relevance grading
          |       -> sufficient? generate (original question) -> grounding critic
          |       -> insufficient? rewrite query -> re-retrieve -> retry (bounded)
          +-- Evaluation: offline Baseline vs ReGenRAG harness (HR@K, MRR, nDCG)
          +-- PostgreSQL 16 + pgvector (sessions, documents, 384-dim chunks)
```

See:
- [Architecture](docs/architecture.md)
- [RAG Pipeline](docs/rag_pipeline.md)
- [Project Structure](docs/project_structure.md)
- [Development Guide](docs/development.md)
- [AI Agent Guide](AGENTS.md)
- [Skills & MCP Integrations](docs/skills.md)

## Technology stack

| Area            | Technology                                             |
| --------------- | ------------------------------------------------------ |
| Backend         | Python 3.11+, FastAPI, Pydantic / pydantic-settings, SQLAlchemy, Alembic, httpx |
| AI / RAG        | Sentence Transformers (`all-MiniLM-L6-v2`), Groq, optional Gemini fallback, OpenAI, Ollama, Anthropic, RAGAS, PostgreSQL + pgvector |
| Frontend        | React 18, TypeScript 5.6, Vite 5.4, `lucide-react`, plain CSS |
| Testing         | Pytest, ReportLab (PDF fixtures)                       |
| Infrastructure  | Docker, Docker Compose                                 |

## Repository structure

See [docs/project_structure.md](docs/project_structure.md) for the complete annotated tree.

```text
ReGenRAG/
├── AGENTS.md           # Single source of truth for AI coding agents
├── backend/            # FastAPI app, Alembic migrations, RAG modules, pytest suite
├── frontend/           # React + TypeScript + Vite workspace UI
├── data/               # uploads/ (git-ignored), processed/, evaluation/cases.json
├── docs/               # architecture, rag_pipeline, project_structure, development, skills
├── docker-compose.yml
└── README.md
```

## Development roadmap

| Phase | Scope |
| ----- | ----- |
| **Phase 0** | **Foundation** — app shell, config, DB foundation, health endpoint, Docker. ✅ |
| **Phase 1** | **Database & session infrastructure** — PostgreSQL, ORM models, Alembic migrations, pgvector schema, upload API, cleanup lifecycle. ✅ |
| **Phase 2** | **Ingestion: PDF loading, chunking, embeddings, pgvector storage** ✅ |
| **Phase 3** | **Retrieval + generation: vector search, grounded answers, refusal** ✅ |
| **Phase 4** | **Retrieval grading: similarity + LLM relevance, failure classification, query rewriting** ✅ |
| **Phase 5** | **Answer generation + grounding critic: LLM-based faithfulness evaluation** ✅ |
| **Phase 6** | **Self-healing / retry loop: bounded recovery from retrieval & grounding failures** ✅ |
| **Phase 7** | **Evaluation: retrieval/answer metrics, offline evaluation harness** ✅ |
| **Phase 8** | **UI, observability & production hardening** — unified workspace, request ID/timing/metrics, standardized errors, hardening (in progress) |

## Local setup

### Prerequisites

- Python 3.11+ (3.10 works for the current foundation)
- Node.js 18+
- PostgreSQL (16+) with the pgvector extension installed
- (Optional) Docker + Docker Compose for the full stack

### Groq, Gemini and RAGAS

Use Python 3.11+ and the existing PostgreSQL database with pgvector. The backend
uses the pinned HTTPX client for both providers. RAGAS keeps the local
sentence-transformer embeddings. No provider SDK or new database migration is needed.

From the repository root in PowerShell, prepare the backend. Skip environment
creation if you already have a working virtual environment.

```powershell
Set-Location backend
py -3.12 -m venv .venv
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
if (-not (Test-Path .env)) { Copy-Item .env.example .env }
```

Keep your database and embedding settings. In `backend/.env`, replace the
provider block with these values and fill in `GROQ_API_KEY` privately. Clear a
previous `LLM_BASE_URL` so the new provider uses its own endpoint.

```dotenv
LLM_PROVIDER=groq
GROQ_API_KEY=
GROQ_RELEVANCE_MODEL=openai/gpt-oss-20b
GROQ_REWRITING_MODEL=openai/gpt-oss-20b
GROQ_GENERATION_MODEL=openai/gpt-oss-120b
GROQ_VERIFICATION_MODEL=openai/gpt-oss-20b
GROQ_RAGAS_MODEL=openai/gpt-oss-120b

LLM_FALLBACK_PROVIDER=
GEMINI_API_KEY=
GEMINI_MODEL=gemini-3.5-flash-lite
GEMINI_READ_TIMEOUT_SECONDS=90

LLM_MAX_CONCURRENCY=1
LLM_REQUEST_DELAY_SECONDS=5
LLM_MAX_RETRIES=5
LLM_RETRY_BASE_DELAY_SECONDS=5
LLM_RETRY_MAX_DELAY_SECONDS=60
LLM_MAX_TOKENS=1024

LLM_MODEL=
LLM_API_KEY=
LLM_BASE_URL=
RAGAS_ENABLED=true
RAGAS_MAX_TOKENS=1024
RAGAS_TIMEOUT_SECONDS=300
RAGAS_MAX_RETRIES=1
RAGAS_ANSWER_RELEVANCY_STRICTNESS=1
RAGAS_INTER_QUESTION_DELAY_SECONDS=0
```

**GPT-OSS on Groq.** [20B](https://console.groq.com/docs/model/openai/gpt-oss-20b)
grades relevance, rewrites queries and verifies answers.
[120B](https://console.groq.com/docs/model/openai/gpt-oss-120b) generates answers
and evaluates RAGAS metrics. The four structured stages use
[JSON Object Mode](https://console.groq.com/docs/structured-outputs) with the
existing application and RAGAS validators. Answer generation returns plain text.

Both models use [low reasoning effort](https://console.groq.com/docs/reasoning)
and `include_reasoning=false`. Only the final message content is consumed.
The `max_completion_tokens` budget covers reasoning and visible output, with
a ceiling of 65,536 tokens and a 131,072-token total context window. If a
completion is truncated, increase `LLM_MAX_TOKENS` for the RAG pipeline or
`RAGAS_MAX_TOKENS` for metric calls. The client rejects truncated results.

From `backend`, run the catalog check, then migrate and start the API. The
check uses authenticated model metadata requests only, sends no document or
prompt, and exits nonzero for missing models or credentials. A listing does
not guarantee quota or project permissions. Restart after changing settings.

```powershell
.\.venv\Scripts\python.exe -m app.generation.check_models
.\.venv\Scripts\python.exe -m alembic upgrade head
.\.venv\Scripts\python.exe -m uvicorn app.main:app --host 127.0.0.1 --port 8000
```

In a second PowerShell window at the repository root, run `Set-Location frontend`,
`npm.cmd ci` and `npm.cmd run dev`. Open <http://localhost:5173>.

**Provider selection.** To opt in to failover, set `LLM_FALLBACK_PROVIDER=gemini`
and supply `GEMINI_API_KEY` and a [Gemini model](https://ai.google.dev/gemini-api/docs/models).
This allows the same prompt and document excerpts to be sent to Google after
transient Groq errors or an explicit unavailable-model error. Authentication and
malformed output failures surface directly. For Gemini alone, set
`LLM_PROVIDER=gemini` and clear `LLM_FALLBACK_PROVIDER`. Existing Gemini
installations can still use `LLM_MODEL` and `LLM_API_KEY` when the Gemini-specific
values are absent. OpenAI, Anthropic and Ollama retain their existing settings.

**Rate limits.** Each provider shares one queue across chat, all stages and
RAGAS in a backend process. Use a single worker for one shared quota. Each
attempt takes a concurrency slot and starts at least five seconds after the
previous start by default. HTTP 429, transient service failures and network
errors use exponential backoff with jitter. A longer `Retry-After` extends the
provider cooldown past the local delay cap. The default ceiling is six requests
per completion, including one reserved for Gemini when enabled. Retries may
incur charges. `MAX_RAG_RETRIES` controls retrieval recovery separately.
`RAGAS_TIMEOUT_SECONDS` applies per metric and includes queue time.
When an HTTP 429 cooldown exceeds that budget, evaluation keeps the provider
on cooldown. The configured fallback can use the remaining attempts within
the same retry limit. Without a fallback, resume the question after the quota
resets. Normal chat retries are unchanged.
The previous `RAGAS_MIN_REQUEST_INTERVAL_SECONDS`, `RAGAS_RATE_LIMIT_MAX_RETRIES`,
`RAGAS_RETRY_BASE_DELAY_SECONDS` and `RAGAS_RETRY_MAX_DELAY_SECONDS` still work
when the corresponding `LLM_*` values are absent.

**Reusing a dataset after session expiry.** Benchmark questions and scores
survive cleanup. The uploaded PDF and its index expire with the workspace.
Upload the same source PDF in the workspace, wait for processing, refresh the
evaluation dashboard and select that PDF under **Target Document**. The
dashboard sends its current session ID and document ID together. This selection
overrides old import references for the run and leaves the saved questions intact.
Retrieval remains session-scoped. Use a workspace containing just the benchmark
source if other documents would affect the comparison.

The backend checks each required session and indexed document before starting
or resuming retrieval. Active evaluation work renews the normal rolling session
lifetime during provider waits. A shared PostgreSQL advisory lock also protects
the evaluation from cleanup if the host sleeps through a renewal. The lock
ends with the evaluation or its database connection. Normal idle expiry resumes
after the run. Closing a session still removes its contents.
If a source disappears, the run stops and keeps the results already saved.

**Retry an evaluation.** In the evaluation dashboard, choose **Retry** beside
one question or **Resume Evaluation** for all outstanding questions. The API
also accepts an optional list of question IDs from the run’s results.

```http
POST /api/v1/evaluation/runs/{run_id}/resume
Content-Type: application/json

{"question_ids":["<question_id>"],"stop_on_rate_limit":true}
```

Omit `question_ids` to resume all eligible rows. To use a re-uploaded PDF,
include its `session_id` and `document_id` on the start or resume request.
Completed questions stay intact.
A metric retry uses the saved answer and evidence and preserves every numeric
score, including zero. A missing reference answer is an intentional skip.
Questions that failed before generating an answer still need an active session
with the relevant PDFs. Set `stop_on_rate_limit` to `false` on run creation or
resume to continue with later questions after a 429.

### Backend on macOS and Linux

The backend requires a PostgreSQL database. Set it up once, then configure env.

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate   |  macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

test -f .env || cp .env.example .env
# Configure DATABASE_URL and the provider settings above.
python -m app.generation.check_models   # Groq or Gemini
alembic upgrade head        # create the schema (sessions, documents, chunks)

uvicorn app.main:app --reload --port 8000
# -> http://127.0.0.1:8000/ready  => {"status":"ok","service":"ReGenRAG","database":"connected"}
```

API endpoints (`/api/v1`):

```text
POST   /api/v1/sessions                        create a session
GET    /api/v1/sessions/{id}                    session metadata
DELETE /api/v1/sessions/{id}                   close a session + cleanup
POST   /api/v1/sessions/{id}/documents         upload and ingest a PDF
GET    /api/v1/sessions/{id}/documents         list session documents
POST   /api/v1/sessions/{id}/query             ask a question (self-healing RAG)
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

Vite proxies API requests to `http://127.0.0.1:8000` in development. Leave
`VITE_API_BASE_URL` blank so the browser uses the frontend origin for login
in both development and production. See [testing sign-in locally](docs/development.md#testing-sign-in-locally).
`npm run build` produces a production build in `frontend/dist/`.

### Full stack with Docker

See [production setup and verification](docs/production.md) for account creation,
the isolated HTTPS smoke test, and the optional Caddy profile. Production
requires a private database password, explicit domain and authentication.
Enable `EMAIL_ACCOUNTS_ENABLED` with SMTP for verified public signup and
password recovery. Operator accounts can still sign in with a username.
Local development supports a file mailbox and optional anonymous access. Run
`alembic upgrade head` before starting an existing local installation.

The dashboard submits evaluations and retries with `?background=true`, receives
HTTP 202, then polls the run. Clients that omit this option keep their existing
synchronous responses. A worker restart preserves committed answers and scores.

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
- Provider retries follow the [shared rate limits](#groq-gemini-and-ragas).
  They do not repeat retrieval or consume a RAG retry. Gemini's read timeout
  defaults to 90 seconds per attempt (`GEMINI_READ_TIMEOUT_SECONDS`).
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

Historical results from Phase 6/7 verification:

```text
Phase 6 RAG Service Tests: 23/23 passed
Query Rewriter Tests:       6/6 passed
Retriever Tests:            9/9 passed
Full Test Suite (Phase 7): 283 passed, 4 failed (subsequently addressed in 95948e2)
```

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

## License

See [LICENSE](LICENSE).
