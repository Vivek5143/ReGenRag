# AI Agent Skills & MCP Integrations

This document records the agent skills already available in the development
environment, connected MCP servers, and verified official external skill
sources evaluated for ReGenRAG.

> **Safety rule:** No third-party skills are installed automatically into this
> repository. Review source, scripts, hooks, permissions, and MCP definitions
> before installing any external skill.

---

## 1. Already Installed Locally (Global Environment)

These skills are already present in the developer's global skills directory
(`~/.agents/skills/`) and require no reinstallation:

| Category | Skills | Use in ReGenRAG |
| --- | --- | --- |
| **GSD (Get Shit Done)** | `gsd-new-project`, `gsd-map-codebase`, `gsd-plan-phase`, `gsd-execute-phase`, `gsd-verify-work`, `gsd-code-review`, `gsd-debug`, `gsd-docs-update`, `gsd-progress`, `gsd-audit-fix`, `gsd-secure-phase`, `gsd-ui-review`, etc. | Roadmap tracking, phase planning, systematic debugging, verification, and docs sync |
| **Code Review & Security** | `review-bugbot`, `review-security` | Reviewing diffs for logic bugs and security regressions |
| **Lean Engineering** | `ponytail`, `ponytail-review`, `ponytail-audit` | Keeping changes minimal and avoiding bloat/over-engineering |
| **Frontend Design** | `impeccable`, `design-taste-frontend` | UI polish, responsive layout, accessibility review |

---

## 2. Connected MCP Integrations

| MCP Server | Purpose | Scope |
| --- | --- | --- |
| `supermemory_supermemory` | Persistent cross-session project memory (architecture decisions, root causes, conventions) | Project namespace configured per workspace. Never store secrets or credentials. |

---

## 3. Verified Official External Skill Sources (Not Installed)

Install only if needed for a specific workflow; prefer project-scoped installs
or reviewing the source repository first.

| Source | Maintainer / Status | Categories Covered | Official Install Reference |
| --- | --- | --- | --- |
| [obra/superpowers](https://github.com/obra/superpowers) | Community-standard methodology framework (`obra`) | Brainstorming, TDD, systematic debugging, implementation planning, code review, verification before completion | Claude Code: `/plugin install superpowers@claude-plugins-official` or `/plugin marketplace add obra/superpowers-marketplace` then `/plugin install superpowers@superpowers-marketplace`; universal CLI: `npx skills add obra/superpowers`; Antigravity: `agy plugin install https://github.com/obra/superpowers` |
| [anthropics/skills](https://github.com/anthropics/skills) | Official Anthropic repository | Reference `SKILL.md` format, PDF/document workflows, web app testing, API guides | `npx skills add https://github.com/anthropics/skills --skill <skill-name>` |
| [vercel-labs/agent-skills](https://github.com/vercel-labs/agent-skills) | Official Vercel Labs repository | React best practices, web tooling, `skills` CLI ecosystem | `npx skills add vercel-labs/agent-skills --skill vercel-react-best-practices` |
| [timescale/pg-aiguide](https://github.com/timescale/pg-aiguide) | Official Timescale MCP + plugin | PostgreSQL schema design, indexing, query optimization, and `pgvector` best practices | Claude Code: `/plugin marketplace add timescale/pg-aiguide` then `/plugin install pg-aiguide@timescale-pg-aiguide` |

*(No standalone official FastAPI or sentence-transformers skill repo was needed or verified; `AGENTS.md` and `docs/rag_pipeline.md` capture the repository's exact FastAPI, SQLAlchemy, Alembic, and RAG conventions.)*

---

## 4. Compatibility Notes

- **Antigravity / Codex / Claude Code:** All read `AGENTS.md` in the repository
  root. Avoid duplicating rules across `AGENTS.md` and `GEMINI.md`.
- **Optional repo-level CI:** No `.github/workflows/` directory currently exists;
  adding CI for `pytest` (with a `pgvector/pgvector:pg16` service container) and
  `cd frontend && npm run build` is recommended for Phase 8 hardening.

---

## 5. Pre-Installation Security Checklist

Before adding any skill, plugin, or MCP server:

1. Confirm the original GitHub repository and maintainer.
2. Check whether it is already installed globally to avoid duplicates.
3. Inspect `SKILL.md`, bundled scripts, hooks, and MCP server permissions.
4. Confirm it does not request unnecessary network access, credentials, or
   write permissions outside the workspace.
5. Prefer installing only the specific skill needed rather than bulk packs.
6. Document the source, version/commit, and purpose in this file.
