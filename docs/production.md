# Production setup and verification

Use one host with Docker Compose 2.39 or later, one API process, and one
public HTTPS origin. The browser signs in to the same origin as the API.
Caddy handles public TLS. PostgreSQL, pgvector and the API use the private
Compose network. Keep that network restricted to the application services
because Uvicorn trusts the proxies on it.

## Check a release locally

From the repository root with Python 3.11+ and Docker running, use

```bash
python deploy/smoke.py
```

The check builds both images, creates a random Compose project with its own
volumes and dummy offline provider, migrates a fresh database, and uses a
loopback HTTPS port. It trusts the temporary Caddy CA only in the test client.
It checks sign-in, session creation and removal, the evaluation dashboard API,
and sign-out. It removes the temporary services and volumes on exit.
It does not exercise model downloads, real DNS or external inference.

For a release from Git, inspect `git status --short --untracked-files=all`
and include the runtime sources, tests, lockfiles, all migrations through
`0004`, both Dockerfiles, Nginx, Compose, the deployment files and CI workflow.
Keep credentials, local tooling, user PDFs and evaluation exports outside Git.
Repeat the check from a clean checkout of the release commit.

## Prepare the host

1. Keep the database on persistent storage. Back it up before upgrading.
   Back up persistent uploads consistently with the database while observing
   the application's retention policy. Restore into a separate environment
   to verify backups. Never point the automated test suite at this database.
2. Use `deploy/compose.env.example` as the template for a **new**
   `.env.production` in the repository root. Set `PUBLIC_DOMAIN` to the
   hostname without the scheme or path. Supply a unique URL-safe random
   `POSTGRES_PASSWORD` of at least 32 characters using a password manager.
   For existing volumes, use the actual database role and password. Compose
   initialization variables do not rotate existing passwords. Keep the same
   project name and previous upload mounts on upgrades.
3. Create `backend/.env.production` from `backend/.env.example`. Keep both
   production files readable only by the deploying account. Provide the real
   Groq credentials and the existing optional fallback settings through the
   host's secret store. Leave `TEST_DATABASE_URL` blank. Compose sets the
   database URL, production mode, storage paths, HTTPS origin, rate limit and
   metrics settings. Leave metrics disabled on public hosts.
4. Create a separate account per person. From `backend/` in the Python
   environment with `requirements.txt` installed, run

   ```bash
   python -m app.core.auth alice
   ```

   Enter the password twice at the hidden prompts. Put the generated salted
   record in `APP_USERS` in the private backend configuration. Separate multiple
   records with commas. Treat the records as sensitive. Names are stable owner
   IDs. Never reassign a former user's name. To change or remove access, update
   the records and recreate the API container. This invalidates existing logins.
5. Allow outbound access to the configured providers and the embedding model
   registry for the initial local model download. The model cache persists on
   its own volume. Ensure sufficient memory, free disk and provider quota.

Validate the production settings without printing secrets or opening ports.

```bash
docker compose --env-file .env.production --profile tls config --quiet
docker compose --env-file .env.production build
docker compose --env-file .env.production run --rm --no-deps backend python -c "from app.core.auth import validate_deployment; validate_deployment()"
```

## Public cutover

Only after approval, point the hostname to the host, allow inbound TCP 80 and
443, and start the TLS profile. Protect SSH separately. Do not expose the
database or backend ports. The optional frontend diagnostic port binds only to
loopback.

```bash
docker compose --env-file .env.production --profile tls up -d --wait
docker compose --env-file .env.production --profile tls ps
```

Verify `/health` and `/ready`, the HTTPS certificate, and a signed-out 401 on
`/api/v1/evaluation/overview`. Sign in from two separate browser profiles and
verify each sees only its own PDFs and history. Check a small non-sensitive
PDF end to end before admitting users. Monitor disk space, failed requests,
provider limits and background progress. If the upgrade fails, stop traffic,
restore the previous images and restore the verified backup if needed. Never
remove production volumes during rollback.

## Operational boundaries

- The first startup runs Alembic. For a local Python upgrade run
  `alembic upgrade head` from `backend/` before starting the API. Revision
  `0004` leaves previous sessions and datasets unassigned. They remain
  available in unauthenticated local development. Production accounts cannot
  see them. Keep development bound to loopback on a separate database.
- Production requires login. The eight-hour HttpOnly, Secure, SameSite=Strict
  cookie is held by one API process and is invalidated by restart or logout.
  Use `POST /api/v1/auth/login` with JSON fields `username` and `password`.
  Keep the cookie and send `X-ReGenRAG: 1` on all writes, including login
  and logout. `GET /api/v1/auth/session` reports the current account.
  Sign-out ends browser access. Use **Clear workspace** for immediate PDF
  deletion. Evaluation answers and evidence are stored with the dataset
  beyond workspace expiry. Delete the dataset when retention is no longer needed.
- One evaluation runs at a time. Background start and resume return HTTP 202
  after preflight. A second job receives HTTP 409. The dashboard polls the
  run every five seconds. A database connection holds the worker lock. Avoid
  transaction-pooling proxies or idle transaction timeouts shorter than a run.
  A disconnected worker releases its lock. Loading the run repairs interrupted
  status so a user can resume the missing work. No provider charges are
  automatically initiated by a restart.
- Do not scale replicas or Uvicorn workers until login sessions, throttling and
  provider queues are shared. This setup supports operator-managed accounts
  and has no public registration or password reset service.
