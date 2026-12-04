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
7. Nothing extra for the verifier: it runs as its own container (`VerifierContainer`, built from
   `deploy/verifier.Dockerfile`) behind the same Worker, with Internet access disabled. It needs one more secret,
   `VERIFIER_SERVICE_TOKEN` (section 2); see "Verifier container" in section 5.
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
| `VERIFIER_POOL_SIZE` | var (committed) | number of verifier containers the Worker spreads verify requests over (4); see section 5 |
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
| `STORAGE_LOCAL_PERSISTENT` | var | self-hosted only (local root on a persistent disk); leave unset on Cloudflare |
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
| `VERIFIER_MODE` | var | `service` (required on hosted profiles) |
| `VERIFIER_URL` | var | `https://<staging hostname>/internal/verify`, the gateway's internal verify route; the backend posts to `<VERIFIER_URL>/run` |
| `VERIFIER_TOKEN` | secret | the same value as `INTERNAL_DISPATCH_TOKEN`; required on hosted profiles. The backend presents it to the gateway's `/internal/verify/run` |
| `VERIFIER_SERVICE_TOKEN` | secret | a second random token of at least 32 characters, different from `INTERNAL_DISPATCH_TOKEN`. The Worker passes it to the verifier container as that container's `VERIFIER_TOKEN` and presents it on every run. It never reaches the API or ingest containers |
| `VERIFIER_MAX_CPU_SECONDS`, `VERIFIER_MAX_WALL_SECONDS`, `VERIFIER_MAX_MEMORY_MB`, `VERIFIER_MAX_PROCESSES`, `VERIFIER_MAX_FILE_BYTES`, `VERIFIER_MAX_OUTPUT_BYTES` | var | optional caps the verifier service applies to every run; the defaults (10, 20, 1024, 16, 1048576, 65536) equal the verifier limits in `config/runtime.example.yaml`. They reach only the verifier container |

The `VERIFIER_MODE`, `VERIFIER_URL` and `VERIFIER_TOKEN` names are in `CONTAINER_ENV_NAMES` in
`deploy/worker/src/containers.ts`, so they reach the API and ingest containers. Hosted profiles require
`VERIFIER_MODE=service`, `VERIFIER_URL` and `VERIFIER_TOKEN`; a container refuses to start without them.
The verifier container gets none of them: it receives only `VERIFIER_TOKEN` (the value of
`VERIFIER_SERVICE_TOKEN`) and the `VERIFIER_MAX_*` names (`VERIFIER_ENV_NAMES` in `containers.ts`).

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
- The backend calls the verifier through `https://<staging hostname>/internal/verify/run` with no Access
  credentials, so Access must not block that one path. Add a separate Access application for that path with a
  Bypass policy (https://developers.cloudflare.com/cloudflare-one/access-controls/policies/common-policies/,
  "Bypass a public endpoint"); the gateway still answers 404 to any request without the dispatch token.

## 4. Migrate the staging database

From a trusted machine (not a container), with the `postgres` extra installed. Both commands load and validate all
settings first, so the machine's environment (or an env file named by `TRIBUNAL_ENV_FILE`) needs the staging values
with these changes, because the in-image paths do not exist there:

- `RUNTIME_CONFIG` points to a local copy, for example `backend/config/runtime.example.yaml`.
- `PDF_FONT_REGULAR` (required on hosted profiles) and `PDF_FONT_BOLD`, if set, point to font files that exist on this machine.
- `VERIFIER_MODE` = `service`, `VERIFIER_URL` set to the verifier route's address and `VERIFIER_TOKEN` set (the
  staging profile rejects anything else); any URL and token work for these two commands, which do not call the verifier.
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

`wrangler deploy` (including `--dry-run`) builds the three container images (`deploy/api.Dockerfile`,
`deploy/ingest.Dockerfile`, `deploy/verifier.Dockerfile`, `linux/amd64`, build context the repository root), so the
machine running it needs a running Docker daemon. On a host without Docker, run the dry run in CI or on a machine that has it.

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
that restarts them. The cron does not call the verifier containers, so they stop 15 minutes after their last run;
after rotating `VERIFIER_SERVICE_TOKEN`, stop them too, or runs fail until they do.

### Verifier container

The verifier runs model-written programs, so it is kept away from everything else:

- Internet access is off. The Worker starts it with `enableInternet: false` (the Durable Object Container API:
  https://developers.cloudflare.com/containers/api/durable-object-container/#start; "To block a destination on every
  port, start the container with enableInternet: false":
  https://developers.cloudflare.com/containers/configuration/outbound-traffic/) and registers no outbound handler,
  so no request leaves it (https://developers.cloudflare.com/sandbox/concepts/security/). The code passes it
  explicitly rather than relying on the default; the Containers migration guide notes that the older `Container`
  class allowed Internet access by default
  (https://developers.cloudflare.com/containers/guides/migrate-to-durable-object-container-api/).
- Its environment is only `VERIFIER_TOKEN` and `VERIFIER_MAX_*` (no database URL, keys or other tokens). When
  `VERIFIER_SERVICE_TOKEN` is unset or equal to `INTERNAL_DISPATCH_TOKEN`, the Worker neither starts the container
  nor forwards a request to it: the gateway answers 503 (the slot ends `needs_review`) and logs why. A program that
  took over the container therefore cannot learn the token that drives job drains.
- It is reachable only through the gateway: `POST /internal/verify/run` with `Authorization: Bearer
  <INTERNAL_DISPATCH_TOKEN>`. The gateway forwards only the body to the container's `/run`, with
  `VERIFIER_SERVICE_TOKEN` in place of the caller's header. Any other method, path under `/internal/`, or missing
  or wrong token gets 404.
- The local `docker run` flags in the header of `deploy/verifier.Dockerfile` (`--read-only`, the size-capped `/tmp`
  tmpfs, `--memory`, `--restart`) do not apply on Cloudflare. The instance type sets the memory and disk bounds,
  and the Worker starts a stopped container again on the next request.
- The hosted root filesystem is therefore writable, and `/tmp` is on the instance disk rather than a 64 MB tmpfs.
  Two things keep a program from leaving files for later programs:
  - The image removes write permission for everyone from every directory except `/tmp`. The base image ships
    `/var/tmp` and `/run/lock` world-writable.
  - At start, the service walks the filesystem (except `/proc` and `/sys`). It refuses to serve if the sandbox
    user could write any directory or file outside `/tmp`, `/dev/shm` and `/dev/mqueue`. After every run the
    service removes the sandbox user's files from `/tmp` and `/dev/shm`, and no program can create a queue in
    `/dev/mqueue`.

  When the check fails, the service writes one line to the container log, starting `verifier: the sandbox user
  can write outside` or `verifier: could not check`, and exits. The container stops and every verify request
  fails: the slots end `needs_review`. The next request starts the container again, and it exits the same way.
  Read the container log and fix the image; there is no setting that skips the check.

Sizing. The verifier runs as `standard-1`: 1/2 vCPU, 4 GiB memory, 8 GB disk
(https://developers.cloudflare.com/containers/platform/limits/). `VERIFIER_MAX_MEMORY_MB` and the example
configuration's `memory_mb` are both 1024, an address-space cap on each program process. One process at that cap
plus the service and `tini` (tens of MiB) needs about 1.1 GiB of the 4 GiB, leaving about 2.9 GiB. As with
`--memory` locally, the instance's 4 GiB is the outer bound on a whole run (up to `max_processes` processes plus
shared memory). Exceeding it fails the run; if the kernel kills the service too, the container exits, that slot ends
`needs_review`, and the next request starts the container again. Keep `VERIFIER_MAX_MEMORY_MB` under about 3000 on
`standard-1`, or choose a larger instance in `containers.ts`. `basic` (1 GiB) cannot hold one process at the cap, and
the runtime does not accept it for `ctx.container.start()` anyway
(https://developers.cloudflare.com/containers/configuration/scheduling-policy/). At 1/2 vCPU, `cpu_seconds` 10 needs
about 20 s of wall time, the same as `wall_seconds` 20, so either limit can end a CPU-bound run.

Pool size. The service runs one program at a time per container; a second request waits for the first. Generation
verifies on at most `per_paper` (2, `config/runtime.example.yaml`) threads per paper, so `VERIFIER_POOL_SIZE` 4 is one
verifier per thread when each of the two API containers (`API_POOL_SIZE`) generates one paper. More papers at once
share the four, picked at random per request, so two runs can meet on one container. Nothing waits without bound: the
backend gives up after `wall_seconds` + 10 s (30 s), and a verifier that is busy, still starting (the Worker waits up
to 60 s for it) or down ends that slot `needs_review` with a reason containing `verifier service unavailable`. In the paper-speed
benchmark (section 6), count those slots; if there are any, raise `VERIFIER_POOL_SIZE`. Each verifier container keeps
running until 15 minutes after its last run, so up to `VERIFIER_POOL_SIZE` `standard-1` instances run while papers are
generated; check that against current pricing.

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
   two minutes for a complete reviewable draft. Record the numbers, and the number of slots that ended
   `needs_review` because the verifier service was unavailable (section 5, "Pool size").
10. A verifier program cannot reach the Internet. On a trusted machine, put the header line
    `Authorization: Bearer <INTERNAL_DISPATCH_TOKEN>` in a file outside the repository (here
    `~/tribunal-dispatch.header`), so the token stays off the command line, and build a request whose program tries
    to connect out:

        python3 - > ~/egress.json <<'EOF'
        import json
        program = """
        import json, socket
        reached = {}
        for host in ("1.1.1.1", "example.com"):
            try:
                socket.create_connection((host, 443), timeout=5).close()
                reached[host] = True
            except OSError:
                reached[host] = False
        print(json.dumps(reached))
        """
        print(json.dumps({"program": program}))
        EOF
        curl -sS -X POST https://<staging hostname>/internal/verify/run \
          -H @"$HOME/tribunal-dispatch.header" -H "Content-Type: application/json" --data @"$HOME/egress.json"

    Pass: status `ok` and `last_line` `{"1.1.1.1": false, "example.com": false}`. Any `true` means the verifier can
    reach the Internet: stop and do not promote. Then send the same request without the header file; it must get 404.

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
