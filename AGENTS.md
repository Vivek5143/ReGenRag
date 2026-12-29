# AGENTS.md — ReGenRAG Agent Operating Guide

Single source of truth for AI coding agents working in this repository.
For deeper technical details, see [docs/architecture.md](docs/architecture.md),
[docs/rag_pipeline.md](docs/rag_pipeline.md),
[docs/project_structure.md](docs/project_structure.md),
[docs/development.md](docs/development.md), and
[docs/skills.md](docs/skills.md).

## Project Overview

**ReGenRAG** is a self-healing Retrieval-Augmented Generation (RAG) web
application for temporary, session-scoped PDF document Q&A. Every uploaded PDF,
chunk, and vector embedding belongs to a session and is removed when the session
closes or expires.

Instead of blindly answering with weak evidence, ReGenRAG grades retrieval
(deterministic cosine similarity + LLM relevance), rewrites weak queries and
re-retrieves within a bounded retry loop, evaluates answer grounding via an LLM
judge, and refuses to answer when sufficient grounded evidence is unavailable.

## Development Roadmap & Current Status

| Phase | Objective | Status |
| --- | --- | --- |
| Phase 0 | Foundation and Architecture | Complete |
| Phase 1 | Session and Document Infrastructure | Complete |
| Phase 2 | PDF Ingestion and Vectorization | Complete |
| Phase 3 | Retrieval and Baseline RAG | Complete |
| Phase 4 | Retrieval Grading | Complete |
| Phase 5 | Answer Generation & Grounding Critic | Complete |
| Phase 6 | Self-Healing and Retry Loop | Complete |
| Phase 7 | Evaluation Harness | Complete |
| Phase 8 | UI, Observability & Production Hardening | **Active** |

Do not roll back completed phases or rewrite working RAG modules to match a
generic template.

## Verified Technology Stack

- **Backend:** Python 3.11+ (3.10 also works locally), FastAPI `0.115.6`,
  Pydantic `2.10.4` / `pydantic-settings` `2.7.1`, SQLAlchemy `2.0.36`,
  Alembic `1.14.0`, `httpx` `0.28.1`
- **Database:** PostgreSQL 16 + `pgvector` `0.3.6` (`Vector(384)`)
- **PDF & Embeddings:** `pypdf` `5.1.0`, `sentence-transformers` `3.3.1`
  (`sentence-transformers/all-MiniLM-L6-v2`, local on-device, 384-dim)
- **LLM Providers:** Configurable via env (`LLM_PROVIDER`: `openai`,
  `anthropic`, `ollama`, `gemini`) through a custom `httpx` adapter in
  `backend/app/generation/llm.py` (no LangChain, no LangGraph, no vendor SDKs)
- **Frontend:** React 18, TypeScript 5.6, Vite 5.4, `lucide-react`,
  `@fontsource-variable/dm-sans`, plain CSS (`frontend/src/styles.css`; no Tailwind)
- **Testing:** Pytest `8.3.4`, `reportlab` `4.2.5` (test PDF fixtures)
- **Infrastructure:** Docker, Docker Compose

## Architecture & Module Boundaries

- **API routes (`backend/app/api/routes/`):** Keep thin. Validate inputs with
  Pydantic schemas (`app/api/schemas.py`), call services, and return response
  models. Do **not** wrap domain exceptions in `HTTPException` — let the global
  handlers in `app/core/middleware.py` produce the standardized
  `{"error": {"type", "message", "detail", "request_id", "timestamp"}}` envelope.
- **Core (`backend/app/core/`):** Single settings source (`config.py`), domain
  exceptions (`exceptions.py`), structured logger (`logging.py`), in-memory
  metrics (`metrics.py`), request ID/timing middleware & handlers
  (`middleware.py`), and shared LLM JSON/score parsing (`json_utils.py`).
- **Database (`backend/app/db/`):** SQLAlchemy engine/session (`database.py`),
  shared enums (`enums.py`), and ORM models (`models/`). Never alter existing
  Alembic migrations (`backend/alembic/versions/0001_initial_schema.py`); add a
  new revision for any schema change.
- **Services (`backend/app/services/`):** Session lifecycle, document upload,
  ingestion orchestration, cleanup, safe path storage, and self-healing RAG
  orchestration (`rag_service.py`).
- **RAG layers:** `app/ingestion/` (load, clean, chunk, embed),
  `app/retrieval/` (pgvector store, retriever, context builder, similarity &
  LLM graders, failure classifier, query rewriter), `app/generation/` (LLM
  client protocol + provider adapters, baseline prompt, generator),
  `app/evaluation/` (grounding critic, correctness critic, retrieval metrics,
  offline comparison harness).
- **Frontend (`frontend/src/`):** `pages/` for views, `components/` for UI
  panels, `hooks/` for stateful hooks (`useWorkspace.ts`), `services/api.ts`
  for all backend HTTP calls, `types/` for API DTOs.

## Coding & Operational Conventions

- **Type hints everywhere** in both Python and TypeScript (`strict: true`).
- **Small, minimal changes:** Reuse existing helpers (`core/json_utils.py`,
  `retrieval/context_builder.py`, `services/storage.py`). Do not introduce
  unnecessary abstractions or new dependencies without justification.
- **Configuration:** Read settings only from `app.core.config.settings`. Never
  hardcode API keys, model names, or database URLs. Keep `backend/.env.example`
  in sync when adding settings.
- **Logging:** Use `get_logger(__name__)` with `key=value` messages or the
  supported structured `extra` fields in `app/core/logging.py`. Never log
  uploaded document text, raw LLM responses containing document content, API
  keys, or DB credentials.
- **Migrations:** Changing `EMBEDDING_DIMENSION` or `EMBEDDING_MODEL` output
  dimensions requires a new Alembic migration matching `Vector(<dim>)`.

## Testing Conventions

- Backend tests live in `backend/tests/{unit,integration,evaluation}/` and run
  against an isolated PostgreSQL test database (`TEST_DATABASE_URL` or
  `<db>_test` derived from `DATABASE_URL`).
- Never call live paid LLM APIs or download embedding models in automated tests;
  swap `llm._client` and `embedder._model` with fakes (see `tests/conftest.py`).
- Run before finishing code changes:
  - Backend: `cd backend && python -m pytest` (requires PostgreSQL)
  - Frontend: `cd frontend && npm run build` (runs `tsc -b && vite build`)

## Security Rules

- Never read, print, commit, or log real `.env` values or secrets.
- Always resolve uploaded/deleted file paths through `storage.resolve_upload_path`
  to prevent path traversal; never expose `storage_path` in API responses.
- Keep `backend_cors_origins` explicit (do not use `["*"]` with
  `allow_credentials=True`).
- Validate uploaded PDFs strictly (extension, content type, streamed size limit).
- Never pass `LLM_API_KEY` in URL query strings (use headers, e.g. `x-goog-api-key`).

## Git Workflow

- Make small, reviewable, scoped changes.
- Write clear, conventional commit messages (`feat:`, `fix:`, `docs:`, `chore:`).
- **Never** push to a remote, deploy, or run destructive Git commands
  (`reset --hard`, `push --force`, branch deletion) without explicit user approval.

## Mandatory Agent Workflow

```text
1. Understand the task
2. Inspect the existing implementation
3. Identify dependencies & affected tests
4. Prepare a minimal implementation plan
5. Write or update tests
6. Implement minimal changes
7. Run relevant tests / builds
8. Verify behavior (never claim unrun checks passed)
9. Review final git diff & git status
10. Report results concisely (Passed / Failed / Not executed / Blocked)
```
