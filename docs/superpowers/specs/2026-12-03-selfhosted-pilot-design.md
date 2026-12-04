# Self-hosted pilot: Docker Compose behind a Cloudflare Tunnel

Status: approved by the instructor on 2026-12-05 (sign-in: Google and one-time PIN through Access). Branch: `feat/selfhost-pilot` (from `feat/pilot-integration`, which holds the faculty frontend, the question pipeline and the staging work).

## Why

The department pilot should cost nothing to host. The staging design (`docs/staging-runbook.md`) runs on Cloudflare Containers, which need the Workers Paid plan, and its every-minute cron keeps about 14 GiB of containers running all the time (roughly USD 90-100 a month at the listed memory rate, a controller estimate). The instructor chose to self-host instead: one machine runs the whole application with Docker Compose, and a free Cloudflare Tunnel with Cloudflare Access (Zero Trust free plan) publishes it at an https hostname with sign-in. The only costs left are a domain (a few dollars a year, which the instructor will buy) and the model provider's usage.

For now this is a showcase (a portfolio project) with a handful of users, well inside the Zero Trust free plan, running on the instructor's own PC (x86_64, 31 GB RAM, 130 GB free disk). If the department adopts it, it moves to another machine, so moving is a first-class operation: the same backup and restore steps carry the deployment to a new machine. The real past exam papers that sat in `frontend/public/papers/` were deleted at the instructor's request (they are still in the public repository's history; rewriting history was not requested).

## Goals

- One Linux machine with Docker runs the complete application: API, job worker, verifier sandbox, PostgreSQL with pgvector, and the tunnel connector.
- Faculty reach it at `https://<hostname>` on the instructor's domain, signed in by Cloudflare Access; nothing else on the machine is exposed (no ports published on the host's network interfaces).
- `docker compose up -d --build` from a checkout plus one environment file brings it up; migrations run before the API and worker start.
- The hosted safety rules stay in force: OIDC sign-in, https public URL, PostgreSQL, the verifier as a separate service, no stub models, fonts, explicit allowed origins.
- Backups are two things (the database and the stored files) with documented backup and restore commands.
- Moving to another machine is one documented procedure: back up on the old machine, copy the backup and the env file, restore and start on the new one.

## Non-goals

- More than one machine, autoscaling, high availability.
- The Cloudflare Worker, Containers and Queues path: it stays in the repository unchanged and unused by this deployment.
- Automated off-machine backups (documented commands only).
- Changing the application's behaviour, the frontend, or the question pipeline.

## Anti-goals (a failure even if it works)

- A verifier program can reach the database, the API, any other service, any secret, or the Internet.
- Any secret committed to the repository or baked into an image.
- Any service reachable other than through the tunnel and Access (for example a host port left open on the LAN).
- Weakening a hosted-profile rule beyond the one explicit storage exception below.
- Dev sign-in (`AUTH_MODE=dev`, `X-Dev-User`) usable in this deployment.

## Constraints

- Docker Engine with the Compose plugin on a 64-bit Linux machine that stays on while faculty use the system.
- A domain added to the instructor's Cloudflare account (free plan) for the tunnel hostname and the Access application. Zero Trust free plan: check its user limit against the department size.
- The model provider key is a paid usage cost in every option.
- Existing images: `deploy/api.Dockerfile` (backend with openai, s3, postgres extras; `tribunal serve`), `deploy/ingest.Dockerfile` (OCR tools, backend with s3 and postgres extras only), `deploy/verifier.Dockerfile` (the sandbox service; programs run as uid 10001, kill helper 10002; api and ingest images use uid 10010). The CI-built staging images must not change behaviour.
- Facts from the code on `feat/pilot-integration`: `JOB_NOTIFY=none` (the default) makes the worker poll the database, so no queue is needed; `tribunal worker` runs every job kind; stored files reach browsers only through the API (`/api/documents/{id}/file` and the export routes), never through direct storage links; `SERVE_FRONTEND_DIR` is declared in Settings but nothing uses it yet (corrected 2026-12-05: the API does not serve a frontend today, so serving it is part of the code change below); the verifier is called only from generation jobs, which run in the worker, never from API requests; hosted profiles currently require `STORAGE_BACKEND=s3` because container disks are temporary (`backend/src/tribunal/settings.py`, `consistency_problems`).

## Approaches considered

- **A. Everything in Docker Compose, files on a local volume (chosen by the instructor).** Five long-running containers plus a one-shot migration; one narrow code change lets hosted profiles use local storage when the disk is declared persistent. Fewest moving parts; backups are a database dump plus one volume.
- **B. Compose with an S3-compatible store container (MinIO or Garage).** No backend change, but one more service with credentials and bucket bootstrap, storing the same files on the same disk.
- **C. API and worker on the host with systemd and a host PostgreSQL; Docker only for the verifier.** Fewer containers, but manual host setup and harder to rebuild or move.

## Design

### Services and networks

| Service | Image | Networks | Notes |
|---|---|---|---|
| `db` | `pgvector/pgvector:pg16` (pinned) | `data` | Named volume for the data directory; password from the env file; healthcheck. |
| `migrate` | API image | `data` | One-shot `tribunal db-upgrade`; `api` and `worker` start only after it completes successfully. |
| `api` | API image plus the built frontend | `data`, `egress` | `tribunal serve` on port 8080; serves the frontend through `SERVE_FRONTEND_DIR`; storage volume mounted; needs egress for the Access signing keys (JWKS). |
| `worker` | ingest image built with the openai extra | `data`, `egress`, `sandbox` | `tribunal worker`; storage volume mounted; listens on no port; egress for the model provider. |
| `verifier` | verifier image | `sandbox` only | Read-only root, size-capped tmpfs `/tmp`, memory cap, restart policy, `VERIFIER_TOKEN` and `VERIFIER_MAX_*` only. |
| `cloudflared` | `cloudflare/cloudflared` (pinned) | `egress` | `tunnel run` with the tunnel token from the env file; the tunnel's published route points the hostname at `http://api:8080`. |

- `data` and `sandbox` are internal networks (no route to the Internet). `sandbox` holds only `worker` and `verifier`; since the worker listens on no port, a verifier program can reach nothing. `db` is never on `sandbox` or `egress`.
- No service publishes a port on the host. Operators reach the API only through the tunnel (or `docker compose exec`).

### Code changes

1. Serve the built frontend: when `SERVE_FRONTEND_DIR` is set, the API serves that directory at `/` (index.html and its assets), after the API routes so `/api/*` and `/healthz` are unaffected; the frontend uses hash routes, so no fallback route is needed.

2. Local storage on a persistent disk (below).

### Local storage on a persistent disk

Add a setting `STORAGE_LOCAL_PERSISTENT` (boolean, default false). On hosted profiles, `STORAGE_BACKEND=local` is accepted only when it is true (and `STORAGE_LOCAL_ROOT` is set); otherwise the existing "must be s3" problem stays. Tests cover both cases. It must also appear wherever the staging tests require every Settings name: the runbook test (`docs/staging-runbook.md`, as an unused row) and the container allow-list test (`deploy/worker/src/containers.ts`, or an explicit exclusion there, since the Cloudflare path never sets it).

### Images

- Worker: one image that has both the OCR tools and the openai extra. Preferred: a build argument on `deploy/ingest.Dockerfile` for the pip extras, defaulting to today's value so the CI-built ingest image is unchanged; compose passes the extras with openai.
- API: the self-hosted API image contains the built frontend (a frontend build stage, so the machine needs only Docker, not Node). The CI-built staging API image must not change behaviour.
- The frontend is built without the dev sign-in (`VITE_AUTH_MODE` unset).

### Settings for this deployment

`APP_PROFILE=production`, `AUTH_MODE=oidc`, `AUTH_JWT_HEADER=Cf-Access-Jwt-Assertion`, `OIDC_ISSUER=https://<team>.cloudflareaccess.com`, `OIDC_AUDIENCE=<Access application AUD tag>`, `OIDC_JWKS_URL=https://<team>.cloudflareaccess.com/cdn-cgi/access/certs`, `OIDC_REQUIRE_EMAIL_VERIFIED=false`, `PUBLIC_BASE_URL` and `ALLOWED_ORIGINS` = `https://<hostname>`, `DATABASE_URL` pointing at `db`, `STORAGE_BACKEND=local`, `STORAGE_LOCAL_PERSISTENT=true`, `STORAGE_LOCAL_ROOT` on the shared volume, `JOB_NOTIFY=none`, `VERIFIER_MODE=service`, `VERIFIER_URL=http://verifier:8080`, `VERIFIER_TOKEN` (shared by worker and verifier), `SIGNING_SECRET`, `OPENAI_API_KEY`, the three `TRIBUNAL_*_MODEL` names, `ADMIN_EMAILS`, `SERVE_FRONTEND_DIR`. Secrets live in one env file kept outside the repository; the repository carries a template with every name and no values.

### Cloudflare side (done by the instructor, documented step by step)

The domain is `happypaperfinds.fyi`, registered through Cloudflare Registrar (already a zone on the account); the application's hostname is `app.happypaperfinds.fyi` (a single-level name, covered by the free certificate). Create the Zero Trust organization (free plan); create a Google OAuth client and add Google as an Access login method, and enable one-time PIN as the second; create a remotely managed tunnel and copy its token into the env file; add a published application route for `app.happypaperfinds.fyi` to `http://api:8080`; create a self-hosted Access application for that hostname with an allow-list policy of email addresses; copy the team domain and AUD tag into the env file. If the Cloudflare connector is reconnected with Zone Read, DNS Edit, Cloudflare Tunnel Edit and Access Edit, the controller can perform the tunnel, route and Access steps through the API instead; the Google OAuth client stays a manual step.

### Operations runbook (`docs/selfhost-runbook.md`)

Prerequisites; the Cloudflare steps above; filling the env file; first start; checking it works (sign-in, upload, generate, approve, export, and the verifier isolation check below); backup and restore (database dump and the storage volume); updating (pull, rebuild, migrations first); rolling back (restore the backup taken before an update and check out the previous commit).

### How we will know it works

- `docker compose config` validates with the template env file.
- A test or script that reads the compose file and asserts the anti-goals that can be checked statically: no published ports, `verifier` only on `sandbox`, `sandbox` and `data` internal, `db` not on `sandbox` or `egress`, the verifier's environment holds only its allow-list.
- On a machine with Docker (this one once Docker is installed): bring the stack up with stub models (`ALLOW_STUB_PROVIDER` for this check only) and the dev-free frontend, and from inside the verifier container show that connections to `db:5432`, `api:8080` and a public address all fail; then a paper generates, is approved and exports through the API.
- The backend suite, ruff and the text scan pass; the CI-built staging images are unchanged.

## Answers from the code and calls made (builder check, 2026-12-05)

- Environment per service (from the code): every process that builds the application context checks the model provider credentials at start (`provider_credential_problems`, called from `context.py`), so `api` and `worker` both receive the full backend environment, including `OPENAI_API_KEY` and the three `TRIBUNAL_*_MODEL` names, even though only the worker calls the provider (no API route uses retrieval or a provider; embeddings use the local `hashing` provider in the example config). `migrate` needs only what `load_settings` validates. `verifier` receives only `VERIFIER_TOKEN` and `VERIFIER_MAX_*`.
- Runtime config (from the code): both the API and the ingest images copy `backend/config` to `/app/config`, so `RUNTIME_CONFIG=/app/config/runtime.example.yaml` exists in both; the worker image (ingest image with the openai extra) inherits it.
- Identity (from the code; method chosen by the instructor): the backend reads the user from the `email` claim of the token in `AUTH_JWT_HEADER`. The instructor chose two Access login methods, side by side on the Access sign-in page, with no application code change: Google (password and two-factor are Google's; the runbook has the instructor create a Google OAuth client once in Google Cloud Console) and one-time PIN (an emailed 6-digit code, for anyone without a Google account). Both issue Access tokens carrying `email`. An application-level password login was considered and not built: Access sits in front of the whole application, so it would be a second authentication system that no one can reach without passing Access first. Controller call: the Access policy is an explicit allow-list of email addresses (the instructor's, plus any reviewers), never "any Google account", because the application creates a user on first sign-in and generation spends the model provider credits. Service tokens are not used.
- Storage ownership (controller call): the images create the storage directory owned by uid 10010 so a fresh named volume mounted there inherits that ownership; `api` and `worker` mount the same volume at the same path, and both write to it.
- Worker egress (controller call): the worker may reach the Internet and the LAN (it needs the model provider); the anti-goals bind the verifier, which has no route out.
- Verifier limits (controller call): the container memory cap 2 GiB, tmpfs `/tmp` 64 MiB, restart on failure, `VERIFIER_MAX_*` equal to the example config's verifier section, as `deploy/verifier.Dockerfile` documents.
- Backups (controller call): the runbook's backup covers the database dump and the storage volume; the env file (secrets, including `SIGNING_SECRET`) is kept separately in a safe place and is needed for a restore; the runbook says so.

## Left to the builder

Exact file layout (for example `deploy/selfhost/`), image version pins, healthchecks and restart policies, whether backup is a script or documented commands, how the frontend build stage is arranged, the storage volume layout.

## Instructor's answers (2026-12-05)

- Users: a handful (a showcase), inside the Zero Trust free plan's user limit.
- Machine: the instructor's PC for now; a later move to another machine is expected (see Goals).
- Past exam papers in `frontend/public/papers/`: deleted (commit 4343bff). The JSON transcriptions in `data/previous_year_papers/` belong to the legacy app and were left in place pending the instructor's word.
