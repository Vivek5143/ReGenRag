# ReGenRAG — Architecture

## Overview

ReGenRAG is a self-healing Retrieval-Augmented Generation (RAG) system for
evidence-grounded document intelligence. Users open a temporary **session**,
upload PDFs, ask questions, and receive answers grounded in retrieved evidence
with page-wise citations. When retrieval or grounding quality is weak, the
system rewrites the query, re-retrieves, and retries within a bounded limit —
and **refuses to answer** when sufficient evidence cannot be found.

Uploaded documents are **session-scoped and ephemeral**. Closing or expiring a
session removes its PDFs, extracted chunks, and embeddings.

## Core Data Model

```text
Session (ACTIVE | EXPIRED | CLOSED)
   └── Documents (UPLOADED | PROCESSING | PROCESSED | FAILED | DELETED)
          └── DocumentChunks (content, page_number, metadata JSONB, embedding Vector(384))
```

Foreign keys use `ON DELETE CASCADE`, so deleting a session's documents
cascades cleanly to all chunks and embeddings.

## System Architecture

```text
+-----------------------+       REST / JSON       +--------------------------------------+
|  React 18 + Vite UI   | ----------------------> |  FastAPI (backend/app/main.py)       |
|  Upload / Chat /      |                         |  RequestIDMiddleware + CORS          |
|  Sources / Analysis   |                         |  Global domain exception handlers    |
+-----------------------+                         |  /health  /ready  /metrics  /api/v1  |
                                                  +------------------+-------------------+
                                                                     |
                                                                     v
                                                  +--------------------------------------+
                                                  |  Services (app/services/)            |
                                                  |  session / document / ingestion /    |
                                                  |  cleanup / storage / rag_service     |
                                                  +----+------+------+------+------------+
                                                       |      |      |      |
                   +-----------------------------------+      |      |      +----------------------+
                   v                                          v      v                             v
         +-------------------+                   +------------------+ +------------------+ +------------------+
         |  Ingestion        |                   |  Retrieval       | |  Generation      | |  Evaluation      |
         |  loader / cleaner |                   |  vector_store    | |  llm.py adapters | |  grounding       |
         |  chunker /        |                   |  retriever       | |  prompt.py       | |  correctness     |
         |  embedder         |                   |  context_builder | |  generator.py    | |  metrics / CLI   |
         +-------------------+                   |  graders /       | +------------------+ +------------------+
                   |                             |  classifier /    |
                   +--------------------+--------+  query_rewriter  |
                                        |        +------------------+
                                        v
                              +-------------------+
                              |  PostgreSQL 16 +  |
                              |  pgvector (384-d) |
                              +-------------------+
```

Note: Self-healing orchestration is implemented directly in
`backend/app/services/rag_service.py` (no LangChain or LangGraph dependency).

## Backend Layers

| Layer | Path | Responsibility |
| --- | --- | --- |
| Entry point | `app/main.py` | App factory, lifespan cleanup task, middleware, global handlers, `/metrics` |
| API | `app/api/routes/`, `app/api/schemas.py` | Thin HTTP routes and Pydantic request/response contracts |
| Core | `app/core/` | Config (`pydantic-settings`), exceptions, structured logging, in-memory metrics, middleware, shared JSON/score parsing |
| Database | `app/db/`, `alembic/` | SQLAlchemy engine/session, enums, ORM models, migration `0001` |
| Services | `app/services/` | Session/document lifecycle, ingestion orchestration, cleanup, safe file storage, self-healing RAG loop |
| Ingestion | `app/ingestion/` | PDF extraction (`pypdf`), cleaning, chunking, local embeddings (`sentence-transformers`) |
| Retrieval | `app/retrieval/` | pgvector cosine search, query embedding, context builder, similarity & LLM relevance grading, failure classifier, query rewriter |
| Generation | `app/generation/` | Provider-agnostic `LLMClient` protocol + `httpx` adapters (`openai`, `ollama`, `anthropic`, `gemini`), prompt builder, generator |
| Evaluation | `app/evaluation/` | Grounding critic (used in runtime + offline eval), correctness critic, IR metrics, baseline vs ReGenRAG runners, comparator, CLI |

## Error Handling & Observability

- **Global exception handlers** in `app/core/middleware.py` convert domain
  exceptions (`SessionNotFoundError`, `SessionNotActiveError`,
  `DocumentNotFoundError`, `DocumentValidationError`, `DocumentProcessingError`,
  `NoProcessedDocumentError`, `RetrievalError`, `LLMConfigError`, `LLMError`,
  `ReGenRAGError`) and validation/HTTP errors into:
  ```json
  {
    "error": {
      "type": "SessionNotFoundError",
      "message": "...",
      "detail": "...",
      "request_id": "uuid",
      "timestamp": 1700000000.0
    }
  }
  ```
- **Request tracing & logging:** `RequestIDMiddleware` sets/echoes
  `X-Request-ID`, times requests, records HTTP metrics, and logs structured
  `key=value` fields via `_StructuredFormatter` (`request_id`, `method`, `path`,
  `status_code`, `duration_ms`, `user_agent`, `client_ip`).
- **Health endpoints:**
  - `GET /health` — process liveness (`LivenessResponse`: `status`, `service`; no DB call).
  - `GET /ready` — readiness (`HealthResponse`: `status`, `service`, `database`; returns `503` when DB is unreachable).
  - `GET /metrics` — JSON snapshot of in-memory HTTP and RAG latency/count/retry/healing/failure metrics.

## LLM Provider Architecture

`backend/app/generation/llm.py` isolates all provider protocols behind
`LLMClient.complete(prompt, *, max_tokens=512) -> str` using `httpx`:

- `OpenAICompatibleClient` — `openai` and `ollama` (`/chat/completions`)
- `AnthropicClient` — `anthropic` (`/v1/messages`)
- `GeminiClient` — `gemini` (`generateContent`, API key in `x-goog-api-key` header, 1 transient retry for `503` without `retry-after`, `RemoteProtocolError`, or `ReadTimeout`)

Provider, model, API key, base URL, token cap, and timeout are configured via
environment variables in `app/core/config.py`.

## Frontend Architecture

- Single-workspace React 18 + TypeScript + Vite app (`frontend/src/`).
- `hooks/useWorkspace.ts` manages session lifecycle (`sessionStorage`), polling
  for processing documents, uploads, queries, expiry renewal, and session clearing.
- `services/api.ts` centralizes all `fetch` calls and error envelope parsing.
- `pages/QueryPage.tsx` renders the empty/welcome hero and conversation thread.
- `components/` provides `DocumentsPanel`, `QueryForm`, `AnswerPanel`,
  `SourcesPanel`, `RetrievalAnalysis`, and `SystemStatus`.
- Styled with plain CSS (`src/styles.css`) and local `@fontsource-variable/dm-sans`.

## Persistence & Cleanup

- PostgreSQL 16 + `pgvector` stores sessions, documents, chunks, and 384-dim embeddings.
- Uploaded PDFs live under `data/uploads/<session_id>/<document_id>.pdf`.
- Deleting a file via `storage.delete_uploaded_file()` also prunes the session
  directory once empty.
- Closing a session immediately cleans its documents and files. The FastAPI
  lifespan task sweeps expired sessions every `SESSION_CLEANUP_INTERVAL_SECONDS`
  (default `60`; set `0` to disable).

## Known Architectural Notes

- `app/evaluation/grounding.py` is imported at runtime by `rag_service.py` as the
  grounding critic alongside offline evaluation modules.
- `app/generation/llm.py` is shared by generation, relevance grading, query
  rewriting, grounding, and correctness evaluation.
- `0001_initial_schema.py` has no HNSW/IVFFlat vector index (appropriate for
  small session-scoped corpora; evaluate adding one in a new migration if corpus
  sizes grow substantially).
- See [RAG Pipeline](rag_pipeline.md) for the exact step-by-step query flow.
