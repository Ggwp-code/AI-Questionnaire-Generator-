# Staging runbook

The operator's steps for the first staging deploy of Tribunal. It describes what the repository configures
(`deploy/worker/wrangler.jsonc`, `deploy/*.Dockerfile`, `backend/src/tribunal/settings.py`) and nothing more.
No value below is a real account id, hostname, URL, token or key; set your own. Never commit one.

Only `--env staging` is deployed. The top-level Worker configuration also declares consumers for the same
queues, so a plain `wrangler deploy` (no `--env`) would register a second consumer set on the same queues. Always pass `--env staging`.

## 1. What to provision

1. A Cloudflare account on the Workers Paid plan (Containers and Queues need it).
2. Managed PostgreSQL with the `pgvector` extension enabled and a TLS connection URL. This is `DATABASE_URL`.
   The API and OCR containers connect from outside Cloudflare, so the database must accept their connections over TLS.
3. Two R2 buckets, one for uploads (`S3_BUCKET_UPLOADS`) and one for exports (`S3_BUCKET_EXPORTS`), and an R2
   S3 API token with read and write on both. The token gives `S3_ACCESS_KEY_ID` and `S3_SECRET_ACCESS_KEY`;
   the endpoint is `https://<account id>.r2.cloudflarestorage.com` (`S3_ENDPOINT_URL`) and the region is `auto` (`S3_REGION`).
4. Queues `tribunal-ingestion` and `tribunal-generation`, and their dead-letter queues
   `tribunal-ingestion-dlq` and `tribunal-generation-dlq`. Create the dead-letter queues first.
   Note the id of each main queue (`CF_QUEUE_INGESTION_ID`, `CF_QUEUE_GENERATION_ID`), and your account id (`CF_ACCOUNT_ID`).
   Create an API token that can send to these queues (`CF_API_TOKEN`). Confirm in the dashboard whether the token can
   be limited to these two queues; if it cannot, it is account-wide, so treat it accordingly.
5. An OIDC application at your identity provider, with its issuer, audience and keys (JWKS) URL. For
   Cloudflare Access see section 3.
6. The model provider key (`OPENAI_API_KEY`) and the three model ids the runtime configuration reads.
7. The verifier service (`deploy/verifier.Dockerfile`) arrives with the question pipeline's hosted-verifier
   task and is not on this branch. It is meant to run with no network, a read-only root, a size-capped `/tmp`,
   a memory cap and a restart policy. Its Cloudflare configuration is defined by that task, not here.
8. A staging hostname on a zone in your account.
9. Cost to check against current Cloudflare pricing before deploying: the every-minute cron keeps the containers
   running (section 5), so plan for the ingest container and the API containers being on all the time, not only
   while work arrives. This runbook gives no figure.

## 2. Settings

Containers receive only the names listed in `deploy/worker/src/containers.ts` (`CONTAINER_ENV_NAMES`), copied from the Worker's
environment. Everything here is therefore set on the Worker for `--env staging`.

Kinds: "secret" is set with `npx wrangler secret put <NAME> --env staging` (run in `deploy/worker`) and is never
committed. "var (committed)" is already in `env.staging.vars` in `wrangler.jsonc`. "var" is a non-secret
deployment value: because no hostname or account value is committed, set it the same way with `wrangler secret put`
(or add it to `env.staging.vars` in your own uncommitted copy of the config).

| Name | Kind | Value for staging |
|---|---|---|
| `APP_PROFILE` | var (committed) | `staging` |
| `AUTH_MODE` | var (committed) | `oidc` |
| `STORAGE_BACKEND` | var (committed) | `s3` |
| `JOB_NOTIFY` | var (committed) | `cloudflare_queue` |
| `API_POOL_SIZE` | var (committed) | number of API containers the Worker spreads requests over (2) |
| `RUNTIME_CONFIG` | var (committed) | `/app/config/runtime.example.yaml` (inside the image) |
| `APP_NAME` | var | optional display name (default `Tribunal`) |
| `INSTITUTION_NAME` | var | optional |
| `PUBLIC_BASE_URL` | var | `https://<staging hostname>`; must be https |
| `ALLOWED_ORIGINS` | var | comma-separated explicit origins, normally the same https origin; `*` is refused |
| `HOST` | var | image default `0.0.0.0`; leave unset |
| `PORT` | var | image default `8080`; the Worker talks to port 8080, leave unset |
| `DATABASE_URL` | secret | PostgreSQL URL with TLS; must start `postgresql` or `postgres` |
| `DB_POOL_SIZE` | var | optional, default 5 |
| `DB_MAX_OVERFLOW` | var | optional, default 5 |
| `OIDC_ISSUER` | var | issuer of the identity provider |
| `OIDC_AUDIENCE` | var | audience the tokens carry |
| `OIDC_JWKS_URL` | var | URL of the provider's signing keys |
| `OIDC_REQUIRE_EMAIL_VERIFIED` | var | `true` by default; see section 3 for Access |
| `AUTH_JWT_HEADER` | var | header carrying the token; default `Authorization` |
| `ADMIN_EMAILS` | var | comma-separated administrator emails |
| `STORAGE_LOCAL_ROOT` | var | unused with `STORAGE_BACKEND=s3`; leave unset |
| `S3_ENDPOINT_URL` | var | R2 endpoint |
| `S3_REGION` | var | `auto` |
| `S3_BUCKET_UPLOADS` | var | uploads bucket name |
| `S3_BUCKET_EXPORTS` | var | exports bucket name (required by validation) |
| `S3_ACCESS_KEY_ID` | secret | R2 S3 API token id |
| `S3_SECRET_ACCESS_KEY` | secret | R2 S3 API token secret |
| `PRESIGN_TTL_SECONDS` | var | optional, default 600 |
| `SIGNING_SECRET` | secret | at least 32 random characters |
| `INTERNAL_DISPATCH_TOKEN` | secret | random token of at least 32 characters (shorter is refused at start); the Worker presents it to the containers' `/internal/*` drain endpoints. Required when `JOB_NOTIFY=cloudflare_queue` |
| `CF_ACCOUNT_ID` | var | Cloudflare account id; required by `JOB_NOTIFY=cloudflare_queue` |
| `CF_API_TOKEN` | secret | token that may send to the two queues (confirm whether it can be limited to them; otherwise it is account-wide) |
| `CF_QUEUE_INGESTION_ID` | var | id of `tribunal-ingestion` |
| `CF_QUEUE_GENERATION_ID` | var | id of `tribunal-generation` |
| `PDF_FONT_REGULAR` | var | required on hosted profiles; the images set `/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf` |
| `PDF_FONT_BOLD` | var | the images set `.../DejaVuSans-Bold.ttf` |
| `PDF_FONT_FALLBACKS` | var | optional comma-separated font paths |
| `SERVE_FRONTEND_DIR` | var | unused; the Worker serves the frontend as static assets. Leave unset |
| `LOG_LEVEL` | var | default `INFO` |
| `LOG_FORMAT` | var | default `json` |
| `ALLOW_STUB_PROVIDER` | var | leave unset; stub providers are refused on hosted profiles |
| `OPENAI_API_KEY` | secret | model provider key |
| `TRIBUNAL_WRITER_MODEL` | var | model id for the writer role (required) |
| `TRIBUNAL_REVIEWER_MODEL` | var | model id for the reviewer role (required) |
| `TRIBUNAL_REASONER_MODEL` | var | model id for the reasoner role (required) |
| `TRIBUNAL_OCR_LANGUAGE` | var | OCR language, default `eng`; the ingest image ships `eng` and `hin` |
| `TRIBUNAL_WORKER_THREADS` | var | default 2 |
| `VERIFIER_MODE` | var | `service` is required on hosted profiles |
| `VERIFIER_URL` | var | required in service mode |
| `VERIFIER_TOKEN` | secret | required by the verifier service; the API sends it to the verifier |

The `VERIFIER_*` names are in `CONTAINER_ENV_NAMES` in `deploy/worker/src/containers.ts`, so they reach containers.
Hosted profiles require `VERIFIER_MODE=service` and `VERIFIER_URL`, so containers refuse to start until a verifier
service exists (the question pipeline's hosted-verifier task provides it).

`TRIBUNAL_ENV_FILE` (an env file path) is for local use and is not set on the Worker.

Set each secret, for example:

    cd deploy/worker
    npx wrangler secret put DATABASE_URL --env staging

Wrangler prompts for the value; do not put it on the command line or in a file in the repository. Keep any env
file you use for the steps below outside the repository (for example in your home directory); the image build
excludes `.env*` files under `backend/`, but only a file that never enters the tree is safe. The same names and
rules are enforced at container start by `tribunal serve`; to check them earlier, run `tribunal check-config` on a
trusted machine with the same values in an env file named by `TRIBUNAL_ENV_FILE`.

## 3. Cloudflare Access as the identity provider

If staging sits behind Cloudflare Access:

- `AUTH_JWT_HEADER` = `Cf-Access-Jwt-Assertion`
- `OIDC_ISSUER` = the team domain, `https://<team>.cloudflareaccess.com`
- `OIDC_AUDIENCE` = the application's AUD tag
- `OIDC_JWKS_URL` = `https://<team>.cloudflareaccess.com/cdn-cgi/access/certs`
- `OIDC_REQUIRE_EMAIL_VERIFIED` = `false`, because Access tokens carry no `email_verified` claim.

## 4. Migrate the staging database

From a trusted machine (not a container), with the `postgres` extra installed. Both commands load and validate all
settings first, so the machine's environment (or an env file named by `TRIBUNAL_ENV_FILE`) needs the staging values
with these changes, because the in-image paths do not exist there:

- `RUNTIME_CONFIG` points to a local copy, for example `backend/config/runtime.example.yaml`.
- `PDF_FONT_REGULAR` (required on hosted profiles) and `PDF_FONT_BOLD`, if set, point to font files that exist on this machine.
- `VERIFIER_MODE` = `service` and `VERIFIER_URL` set to the verifier service's address (the staging profile rejects anything else); any URL works for these two commands, which do not call the verifier.
- For `check-config`, which also loads the runtime configuration: `TRIBUNAL_WRITER_MODEL`, `TRIBUNAL_REVIEWER_MODEL`,
  `TRIBUNAL_REASONER_MODEL` and `OPENAI_API_KEY`.

    tribunal check-config
    tribunal db-upgrade

`db-upgrade` needs the validated settings (including `DATABASE_URL`) but only uses the database URL.

`tribunal serve` refuses an unmigrated database, so do this before the first deploy and before any deploy that adds migrations.

Take a snapshot of the database (your provider's backup or point-in-time marker) immediately before every
`db-upgrade`, and record it with the commit and image tag you are deploying (see section 7).

## 5. Build and deploy

    cd frontend && npm run build
    cd ../deploy/worker && npm ci
    npx wrangler deploy --env staging --dry-run
    npx wrangler deploy --env staging

The Worker serves `frontend/dist` as static assets and sends `/api/*` and `/internal/*` through itself.
Any `/internal/*` request from outside is answered 404 by the gateway.

`wrangler deploy` (including `--dry-run`) builds the two container images (`deploy/api.Dockerfile`,
`deploy/ingest.Dockerfile`, `linux/amd64`, build context the repository root), so the machine running it needs a
running Docker daemon. On a host without Docker, run the dry run in CI or on a machine that has it.

The config sets `workers_dev` and `preview_urls` to false (top level and `env.staging`), so the Worker is
reachable only through the hostname you attach below, not a `workers.dev` or preview address. Confirm this in the
dashboard after the first deploy.

Then attach the staging hostname to the Worker (Workers & Pages, the `tribunal-staging` Worker, Settings, Domains
& Routes: add a custom domain on your zone). Set `PUBLIC_BASE_URL` and `ALLOWED_ORIGINS` to that hostname and
see below for how changes reach the containers. The Worker's name for `--env staging` is `tribunal-staging`.

A changed secret or var reaches the containers only when they start: a running container keeps the environment it
started with (`containers.ts` passes the environment in `container.start`). The Worker's inactivity timeout is 15
minutes, but the cron (`* * * * *`) calls the containers every minute, so they do not idle-stop while it runs. A
changed secret or var therefore reaches a container only when it is stopped (stop the container instances in the
dashboard, and confirm by checking behaviour afterwards) or when a new version is deployed. The repo has no command
that restarts them.

### Queue consumers and concurrency

`wrangler.jsonc` declares one consumer per queue (batch size 10, 5 retries, dead-letter queue). The
`tribunal-ingestion` consumer sets `max_concurrency` to 1, in both the top-level config and `env.staging`: ingestion
drains all run in the single container `ingest-0`. The cron fires every minute without waiting for the previous drain,
so drains can overlap; the drain endpoint therefore runs one ingestion drain at a time per container and answers
an overlapping one with `{"processed": 0}` at once. The running drain, or the next cron, claims the remaining jobs.
Generation drains are not limited this way.

### Observability and logs

The committed config sets `"observability": {"enabled": true}` for the Worker (top level and `env.staging`), so
Workers Logs record its console output. That setting also turns on container logs; read container
output in the dashboard under the container's instance. Read Worker logs with:

    npx wrangler tail --env staging

or in the dashboard under the Worker's Observability tab.
The services log JSON (`LOG_FORMAT=json`) with secrets redacted; paper text is not logged by default.
Watch the dead-letter queues; a message there is a job the cron drain will still pick up from the database.

## 6. Rollout checks

Run these from another device at the staging hostname:

1. Sign in.
2. Upload a scanned chapter and wait for it to become ready.
3. Generate a paper from it.
4. Reconnect (reload or switch network) during generation; the progress resumes and the paper is not duplicated.
5. Approve and export the paper.
6. Browser traffic uses HTTPS only, with no loopback (`localhost`, `127.0.0.1`) requests (check the network panel).
7. Sign in as a second faculty account on another course; it cannot open the first course's source or answer key.
8. Stop a container mid-job (dashboard, or let it be restarted); after the lease expires a later drain resumes the job and one paper results.
   The example runtime configuration sets the lease to 900 s, so a resume can take up to 15 minutes.
9. Repeat the paper-speed benchmark with cold containers and a concurrent OCR upload: five simultaneous ten-question
   papers from indexed chapters while a long scanned book is ingested. Target p95 under 30 seconds to the first reviewed question and under
   two minutes for a complete reviewable draft. Record the numbers.

Promote to production only after all pass.

## 7. Rollback

Record for every deploy: the commit, the image tag of each container (dashboard, Containers), and the database
snapshot taken before its `db-upgrade`. Keep the previous Worker version and images. To roll back, list versions and
deploy the previous one:

    npx wrangler versions list --env staging
    npx wrangler rollback --env staging

There is no `db-downgrade` command, and a service refuses a database migrated by a newer version ("the database was
migrated by a newer version"). If the new release included a migration, rolling back means one of:

- restore the snapshot taken before that `db-upgrade`, then redeploy the previous commit (data written since the
  snapshot is lost); or
- roll forward with a fix instead.

`wrangler rollback` restores the previous Worker version. This runbook does not claim it also restores the container
images. To run exact earlier images, wrangler accepts an image reference in place of a Dockerfile in the container's
`images` entry; confirm this on your account and wrangler version before relying on it, then point it at the recorded
tag. Otherwise check out the previous commit and redeploy it with `npx wrangler deploy --env staging`. After any
`wrangler rollback`, check which container image the Worker is running (dashboard, Containers) before trusting it.
