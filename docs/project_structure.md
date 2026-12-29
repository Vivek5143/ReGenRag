# Project Structure

Actual layout of the ReGenRAG repository (excluding generated/ignored
directories such as `.git/`, `.venv/`, `node_modules/`, `dist/`, `results/`,
and `graphify-out/`).

```text
ReGenRAG/
├── AGENTS.md                        # Single source of truth for AI coding agents
├── LICENSE
├── README.md                        # Overview, setup, API, roadmap, evaluation
├── docker-compose.yml               # Local stack: backend, frontend, postgres (pgvector)
├── .dockerignore
├── .gitignore
├── backend/
│   ├── __init__.py                  # Enables `python -m backend.app.evaluation.main` from root
│   ├── Dockerfile                   # Python 3.11-slim + CPU torch + requirements
│   ├── alembic.ini
│   ├── .env.example
│   ├── requirements.txt             # Runtime + test deps (reportlab/pytest)
│   ├── alembic/
│   │   ├── env.py                   # Uses app.core.config & Base.metadata
│   │   ├── script.py.mako
│   │   └── versions/
│   │       └── 0001_initial_schema.py  # vector ext + sessions, documents, document_chunks
│   ├── app/
│   │   ├── main.py                  # FastAPI factory, lifespan cleanup, middleware, /metrics
│   │   ├── api/
│   │   │   ├── api_router.py        # Mounts /api/v1 routers
│   │   │   ├── schemas.py           # Request/response Pydantic models
│   │   │   └── routes/
│   │   │       ├── health.py        # GET /health (liveness), GET /ready (readiness)
│   │   │       ├── sessions.py      # POST/GET/DELETE /api/v1/sessions
│   │   │       ├── documents.py     # POST/GET /api/v1/sessions/{id}/documents
│   │   │       └── query.py         # POST /api/v1/sessions/{id}/query
│   │   ├── core/
│   │   │   ├── config.py            # Environment-driven Settings (pydantic-settings)
│   │   │   ├── exceptions.py        # Domain exception hierarchy
│   │   │   ├── json_utils.py        # Shared LLM JSON object & unit-score parsers
│   │   │   ├── logging.py           # Structured key=value stdout formatter
│   │   │   ├── metrics.py           # Thread-safe in-memory Counters & Histograms
│   │   │   └── middleware.py        # RequestIDMiddleware + global exception handlers
│   │   ├── db/
│   │   │   ├── database.py          # Lazy pooled SQLAlchemy engine + get_db dependency
│   │   │   ├── enums.py             # SessionStatus, DocumentStatus
│   │   │   └── models/
│   │   │       ├── session.py       # Session model + utcnow() helper
│   │   │       ├── document.py      # Document model
│   │   │       └── document_chunk.py # DocumentChunk model (Vector(384) + JSONB meta)
│   │   ├── ingestion/
│   │   │   ├── loader.py            # PDF page text extraction (pypdf)
│   │   │   ├── cleaner.py           # Whitespace / text normalization
│   │   │   ├── chunker.py           # Overlapping character window chunker
│   │   │   └── embedder.py          # Lazy cached SentenceTransformer (dimension check)
│   │   ├── retrieval/
│   │   │   ├── vector_store.py      # pgvector cosine distance search + RetrievedChunk
│   │   │   ├── retriever.py         # Query embedding + top-K search wrapper
│   │   │   ├── context_builder.py   # Formats retrieved chunks with page metadata
│   │   │   ├── similarity_grader.py # Deterministic cosine threshold grading
│   │   │   ├── llm_grader.py        # Per-chunk LLM semantic relevance grading
│   │   │   ├── relevance_prompt.py  # Prompt template for relevance grading
│   │   │   ├── failure_classifier.py # NO_RESULTS / LOW_SIMILARITY / LOW_LLM_RELEVANCE / INSUFFICIENT_EVIDENCE
│   │   │   ├── query_rewriter.py    # LLM query reformulation + code-fence JSON parsing
│   │   │   └── query_rewriter_prompt.py
│   │   ├── generation/
│   │   │   ├── llm.py               # LLMClient protocol + OpenAI/Ollama/Anthropic/Gemini httpx clients
│   │   │   ├── prompt.py            # Grounded baseline RAG prompt builder
│   │   │   └── generator.py         # Single-shot answer generation
│   │   ├── evaluation/
│   │   │   ├── __init__.py          # Public API + root CLI alias for `app`
│   │   │   ├── grounding.py         # LLM faithfulness critic (also used at runtime in Phase 6)
│   │   │   ├── correctness.py       # LLM answer correctness critic
│   │   │   ├── prompts.py           # Grounding & correctness judge prompts
│   │   │   ├── metrics.py           # Deterministic HR@K, MRR, nDCG
│   │   │   ├── metrics_wrapper.py   # Per-case & aggregate wrappers
│   │   │   ├── model.py             # EvalCase Pydantic model
│   │   │   ├── result.py            # EvalResult, EvalRunResult dataclasses
│   │   │   ├── evaluator.py         # Optional AnswerEvaluator + evaluate_case/evaluate_run
│   │   │   ├── dataset.py           # JSON loader & sample dataset creator
│   │   │   ├── baseline_runner.py   # Phase 3 baseline runner
│   │   │   ├── regenrag_runner.py   # Phase 6 ReGenRAG runner
│   │   │   ├── comparator.py        # Side-by-side comparison + JSON/CSV report writer
│   │   │   └── main.py              # CLI entry point
│   │   └── services/
│   │       ├── session_service.py   # Create/get/touch/close/expire sessions
│   │       ├── document_service.py  # Validate, stream-save, register, delete uploads
│   │       ├── ingestion_service.py # Orchestrates load -> clean -> chunk -> embed -> persist
│   │       ├── rag_service.py       # Self-healing RAG query orchestration
│   │       ├── cleanup_service.py   # Periodic & on-close session content cleanup
│   │       └── storage.py           # Safe path resolution, delete, empty session dir pruning
│   └── tests/
│       ├── conftest.py              # Isolated Postgres test DB + fake 384-dim embedder
│       ├── factories.py             # Real PDF fixture builder (reportlab)
│       ├── unit/                    # Isolated unit tests
│       ├── integration/             # API end-to-end tests
│       └── evaluation/              # Phase 7 harness tests
├── data/
│   ├── evaluation/cases.json        # Bundled evaluation dataset template
│   ├── processed/                   # Reserved (currently unused)
│   └── uploads/                     # Runtime PDFs (git-ignored except .gitkeep)
├── docs/
│   ├── architecture.md              # System & layer architecture
│   ├── development.md               # Local dev, DB, testing, evaluation guide
│   ├── project_structure.md         # This file
│   ├── rag_pipeline.md              # Detailed RAG pipeline & implementation status
│   └── skills.md                    # Installed skills, MCP, verified external sources
└── frontend/
    ├── Dockerfile                   # Node 22-alpine Vite dev container
    ├── index.html
    ├── package.json
    ├── tsconfig.json
    ├── vite.config.ts
    ├── .env.example
    ├── public/
    │   ├── documents.svg
    │   └── mark.svg
    └── src/
        ├── main.tsx
        ├── App.tsx                  # Workspace shell, topbar, drag-and-drop, dialogs
        ├── styles.css               # Plain CSS styling
        ├── hooks/
        │   └── useWorkspace.ts      # Session, upload, polling, query, clear state
        ├── pages/
        │   └── QueryPage.tsx        # Welcome hero & chat thread
        ├── components/
        │   ├── AnswerPanel.tsx      # Answer display + expandable Sources & Analysis
        │   ├── DocumentsPanel.tsx   # Sidebar/drawer document list & upload/clear controls
        │   ├── QueryForm.tsx        # Prompt input & starter suggestions
        │   ├── RetrievalAnalysis.tsx # Similarity, LLM relevance, rewrite & healing trace
        │   ├── SourcesPanel.tsx     # Page-wise source citations
        │   └── SystemStatus.tsx     # /health & /ready status indicator
        ├── services/
        │   └── api.ts               # Fetch client & standardized ApiError parsing
        └── types/
            ├── query.ts             # Query request/response & grading DTOs
            └── session.ts           # Session, document, health DTOs
```

## Key Module Relationships

- `api/routes/*` → `services/*` (never imports SQLAlchemy internals directly except `documents.py:list_documents` read query).
- `services/ingestion_service.py` → `ingestion/{loader,cleaner,chunker,embedder}` + `services/storage.py`.
- `services/rag_service.py` → `retrieval/*` + `generation/generator.py` + `evaluation/grounding.py` + `services/session_service.py` + `core/metrics.py`.
- `retrieval/llm_grader.py`, `evaluation/grounding.py`, `evaluation/correctness.py` → `core/json_utils.py` + `generation/llm.py`.
- `evaluation/regenrag_runner.py` → `services/rag_service.answer_question` (reuses the production pipeline directly).
