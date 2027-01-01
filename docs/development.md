# ReGenRAG — Development Guide

## Principles

- **Clean boundaries, minimal bloat** — keep routers thin, business logic in
  `services/`, and RAG stages modular.
- **Type hints everywhere** — Python and TypeScript (`strict: true`).
- **One settings source of truth** — `app/core/config.py`, loaded from
  environment variables / `backend/.env`.
- **No secrets in source control or logs** — never commit `.env`, never log API
  keys, DB passwords, document contents, or raw LLM responses.
- **Reuse existing helpers** — `app/core/json_utils.py`,
  `app/retrieval/context_builder.py`, `app/services/storage.py`.
- **Preserve migrations** — add a new Alembic revision instead of editing
  `0001_initial_schema.py`.

## Prerequisites

- Python 3.11+ (3.10 also works locally)
- Node.js 18+ (tested with Node 24)
- PostgreSQL 16+ with the `pgvector` extension
- Docker + Docker Compose (optional)

## Environment Setup

Copy the templates (never commit real `.env` files):

```bash
cp backend/.env.example backend/.env
cp frontend/.env.example frontend/.env   # optional; leave VITE_API_BASE_URL blank
```

Set `DATABASE_URL` (and `LLM_PROVIDER`, `LLM_MODEL`, `LLM_API_KEY` for live
queries). `BACKEND_CORS_ORIGINS` defaults to `http://localhost:5173` and
`http://127.0.0.1:5173`; override as a comma-separated list or JSON array in
production.

## Running Backend Locally

```bash
cd backend
python -m venv .venv
# Windows: .venv\Scripts\activate   |   macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

alembic upgrade head
uvicorn app.main:app --reload --port 8000
```

Verify endpoints:

- `http://127.0.0.1:8000/health` — liveness (`{"status":"ok","service":"ReGenRAG"}`)
- `http://127.0.0.1:8000/ready` — readiness + DB connectivity (`503` if DB is down)
- `http://127.0.0.1:8000/metrics` — JSON HTTP & RAG metrics
- `http://127.0.0.1:8000/docs` — interactive OpenAPI docs

## Running Frontend Locally

```bash
cd frontend
npm install
npm run dev       # http://localhost:5173
```

Type-check and build for production:

```bash
cd frontend
npm run build     # runs tsc -b && vite build -> dist/
npm run preview
```

## Testing sign-in locally

To run the browser regression tests, use Node.js 22 from `frontend/`.
The tests serve the production build on loopback and simulate the API,
including slow session checks. They do not need a mailbox or an API server.

```bash
npm ci
npx playwright install chromium
npm run build
npm run test:auth
```

Install the current backend requirements, apply `alembic upgrade head` and set
`EMAIL_ACCOUNTS_ENABLED=true` in `backend/.env`. Put `http://localhost:5173`
first in `BACKEND_CORS_ORIGINS`. Leave `SMTP_HOST` empty and restart the API.
Keep both servers on loopback.

1. Open `http://localhost:5173` and select **Sign up**. Use an address such
   as `reader@example.com`. The development mailbox saves messages under
   `backend/.local-mail/` without sending anything externally.
2. Open the newest text file, copy the entire link including its fragment,
   then confirm the email and choose a password of 15 to 256 characters.
   Account creation signs you in. Treat these files as private and remove
   test messages when done. Never host this folder.
3. Sign out, select **Forgot password?**, and use the latest reset email.
   After changing the password, sign in again. A reset ends previous sessions.

### Operator accounts

From `backend/`, run `python -m app.core.auth localtest`. Enter a local-only
password twice, put the generated record in `APP_USERS` in `backend/.env`, and
restart the API. Anonymous development requires both a blank `APP_USERS`
and `EMAIL_ACCOUNTS_ENABLED=false`.
Use separate accounts in `backend/.env.production`.

Open `http://localhost:5173` in Chrome or Edge. Leave `VITE_API_BASE_URL`
blank so Vite proxies `/api/`, `/health` and `/ready` to
`http://127.0.0.1:8000`. This keeps the session cookie on the frontend host.
Sign in, refresh to confirm the session persists, then select **Sign out**
in the top bar. Refresh again to confirm the sign-in form returns.
Anonymous documents and evaluation history stay separate from the account.

## Docker Compose

Run `python deploy/smoke.py` from the repository root for an isolated TLS
check. Follow [production setup](production.md) for the required settings.
The API and PostgreSQL stay internal. The frontend binds to loopback.
Production uses a single API process and an optional Caddy HTTPS edge.

CI runs on push/PR to `main` via `.github/workflows/ci.yml` (`alembic upgrade
head` + `pytest` against `pgvector/pgvector:pg16`, plus `frontend` `npm run build`).

## Database & Migrations

Run Alembic commands from `backend/`:

```bash
alembic current
alembic upgrade head
alembic revision -m "describe change"
```

The `document_chunks.embedding` column is `Vector(384)`, matching
`sentence-transformers/all-MiniLM-L6-v2`. The embedder verifies the loaded
model's actual output dimension against `EMBEDDING_DIMENSION` and refuses to
start on mismatch. Changing the dimension requires a new Alembic migration.

## Testing

```bash
cd backend
python -m pytest
```

- Tests use an isolated PostgreSQL database (`TEST_DATABASE_URL` or
  `<DATABASE_NAME>_test` derived from `DATABASE_URL`, auto-created if missing).
- `tests/conftest.py` installs a fake 384-dim embedding model and resets tables
  between tests, so **no** LLM keys, embedding downloads, or network access are
  required.
- Targeted suites:
  - `python -m pytest tests/unit`
  - `python -m pytest tests/integration`
  - `python -m pytest tests/evaluation`

## Running Offline Evaluation (Phase 7)

Upload your evaluation PDF to a session first and copy its UUID:

```bash
# From repo root
python -m backend.app.evaluation.main \
  --dataset data/evaluation/cases.json \
  --session-id SESSION_UUID \
  --out results/

# Or from backend/
cd backend
python -m app.evaluation.main \
  --dataset ../data/evaluation/cases.json \
  --session-id SESSION_UUID \
  --out ../results/
```

Outputs are written to `results/evaluation_report.json` and
`results/evaluation_report.csv`.

## Debugging Tips

- Every HTTP response includes `X-Request-ID`, echoed in stdout logs alongside
  `method`, `path`, `status_code`, and `duration_ms`.
- Check `GET /metrics` for per-stage RAG latencies (`retrieval`, `grading`,
  `generation`, `grounding`), `retry_count_total`, `healing_count_total`, and
  `failure_by_category`.
- Failed PDF ingestions keep the document record in `FAILED` status so it can be
  inspected via `GET /api/v1/sessions/{session_id}/documents`.

## Roadmap Status

| Phase | Scope | Status |
| --- | --- | --- |
| Phase 0 | Foundation & app shell | Complete |
| Phase 1 | PostgreSQL, sessions, documents, Alembic, cleanup | Complete |
| Phase 2 | PDF ingestion, chunking, local embeddings, pgvector storage | Complete |
| Phase 3 | Retrieval & baseline RAG | Complete |
| Phase 4 | Retrieval grading, failure classification, query rewriting | Complete |
| Phase 5 | Grounding & correctness evaluation | Complete |
| Phase 6 | Self-healing retry loop | Complete |
| Phase 7 | Offline evaluation harness & comparator | Complete |
| Phase 8 | Unified UI, observability & production hardening | **In progress** |

See [AGENTS.md](../AGENTS.md) for coding-agent workflow rules.
