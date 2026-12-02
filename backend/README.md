Tribunal backend
================

Tribunal is a multi-subject exam paper generator that writes source-backed questions and routes
them through faculty approval. This package is the backend service and its command line.

Install
-------

    pip install -e "backend[dev,openai,s3]"

The test suite needs the dev, openai and s3 extras (the tests import openai and botocore).
Other optional extras: ocr (ocrmypdf), postgres (psycopg and pgvector), embeddings-local
(sentence-transformers). Python 3.12 or newer.

Environment variables
---------------------

Deployment settings come from the process environment, or from an env file named by
TRIBUNAL_ENV_FILE. Missing or inconsistent values are reported together, by name.

Required on every profile:
  APP_PROFILE          local, test, staging or production
  DATABASE_URL         for example sqlite:///tribunal.db
  RUNTIME_CONFIG       path to the runtime configuration file
  AUTH_MODE            dev or oidc
  STORAGE_BACKEND      local or s3
  SIGNING_SECRET       at least 32 characters

Also required, by profile:
  STORAGE_LOCAL_ROOT   when STORAGE_BACKEND is local
  S3_BUCKET_UPLOADS, S3_ACCESS_KEY_ID, S3_SECRET_ACCESS_KEY   when STORAGE_BACKEND is s3; this
                       also needs the s3 extra (pip install -e "backend[s3]")
  S3_ENDPOINT_URL      set for Cloudflare R2 or another S3-compatible service; omit for AWS
  S3_REGION            auto for R2
  S3_BUCKET_EXPORTS    validated but not used yet, because exports are rendered on request
  OIDC_ISSUER, OIDC_AUDIENCE, OIDC_JWKS_URL   when AUTH_MODE is oidc
  OIDC_REQUIRE_EMAIL_VERIFIED   true by default: a token whose email_verified claim is not true is
                       refused; set false only for a provider that does not send the claim
  Hosted profiles (staging, production): AUTH_MODE oidc, ALLOWED_ORIGINS, an https PUBLIC_BASE_URL,
  a PostgreSQL DATABASE_URL, PDF_FONT_REGULAR and STORAGE_BACKEND s3.
  Staging and production also need Postgres with pgvector, an OIDC provider and the s3 extra.

A paper keeps the configuration it was created with: regenerating, editing and exporting it use that
configuration, and only new papers use the current one.

Tests run on SQLite by default. To run them on PostgreSQL, start pgvector/pgvector:pg16 and set
TRIBUNAL_TEST_POSTGRES_URL to an admin URL such as
postgresql+psycopg://postgres:postgres@localhost:5432/postgres; each test gets its own throwaway database.
CI runs both targets. The test fixture clears every Settings and TRIBUNAL_* variable from your shell first.

AUTH_MODE dev trusts an X-Dev-User header and is for local use and tests only.

Cloudflare Access
-----------------
Behind Cloudflare Access, sign in with the JWT that Access adds to each request:
  AUTH_MODE=oidc
  AUTH_JWT_HEADER=Cf-Access-Jwt-Assertion   the header holds the bare JWT (no "Bearer " prefix); the
                       default, Authorization, still expects "Bearer <jwt>"
  OIDC_ISSUER          the team domain, https://<team>.cloudflareaccess.com
  OIDC_AUDIENCE        the application's AUD tag
  OIDC_JWKS_URL        https://<team>.cloudflareaccess.com/cdn-cgi/access/certs
  OIDC_REQUIRE_EMAIL_VERIFIED=false   Access tokens carry email but no email_verified claim
                       (https://developers.cloudflare.com/cloudflare-one/access-controls/applications/http-apps/authorization-cookie/application-token/)

Runtime configuration
---------------------

RUNTIME_CONFIG points to a YAML file holding models, prompts, OCR, retrieval, limits and text
policy. config/runtime.example.yaml is the template. Its values use TRIBUNAL_* variables:
  TRIBUNAL_WRITER_MODEL, TRIBUNAL_REVIEWER_MODEL, TRIBUNAL_REASONER_MODEL   required
  TRIBUNAL_OCR_LANGUAGE   default eng
  TRIBUNAL_WORKER_THREADS default 2
The openai provider also needs OPENAI_API_KEY. Course content and model names never go in code.

With flagged_page_policy: exclude, a page whose text from a source listed in flag_formulas_on or
flag_tables_on contains a formula or a table is stored but kept out of evidence, because a misread
minus sign or exponent could support a wrong answer. The document stays ready and the documents
list reports the excluded page numbers in its excluded_pages field. Changing these settings, or the outline
settings, re-extracts the book on its next ingest; outline topics that the new outline no longer has are hidden and cannot be
picked for new papers. Renaming an outline topic makes it a faculty topic, which rebuilds keep.

Question pipeline
-----------------

Each slot runs these stages, and every outcome is stored as a pipeline step (stage, attempt,
outcome, feedback, model, revision), listed by GET /api/papers/{pid}/slots/{n}/steps (subject
members only, oldest first; steps with the same timestamp are ordered by id):
  reader         reads the cited passages
  writer         drafts the question; an unparseable draft is recorded as invalid
  structure      mechanical checks (marks, parts, MCQ keys, citations); a failure goes back to the writer
  codegen        writes a verifier program (computational) or extra checks (conceptual); it never sees
                 the proposed answer, rubric or key
  verification   runs the program, or the checks, and compares with the answer
  review         the reviewer returns pass, revise_question, fix_verifier or faculty_review
  reasoner       only when a disputed review is escalated (generation.escalate_disputed_reviews)
  output         released: the revision that was verified and reviewed becomes the slot's draft

Code gen outcomes: ok, unsupported (no program can solve it), invalid (an unparseable reply),
unavailable (the provider failed) and skipped (no codegen role in the configuration).

Each question type's writer is generation.question_types.<type>.writer_role (default writer); the
role's prompt supplies the type's type_instructions. Numerical answers are plain numbers; trace
answers and computational MCQ options may be numbers or strings (regular expression results,
printed output). Verification compares two plain numbers within generation.numeric_relative_tolerance
and anything else as text after whitespace normalisation. A computational MCQ, or MCQ part, passes
only when exactly one option matches the verifier's value and that option is the key.

Routing: revise_question goes to the writer, fix_verifier goes to code gen together with one fault
category (crashed, timed_out, output_too_large, output_wrong_shape, solved_a_different_question,
misread_a_given_value, wrong_method, precision_or_rounding, unsuitable_checks or other). Limits, from
the runtime configuration: generation.max_writer_rounds drafts per slot run (unparseable drafts,
structure failures and revise_question use them up) and generation.max_codegen_rounds code gen
replies per draft (unparseable replies and fix_verifier use them up). If the last writer round ends
in an unparseable draft or a structure failure, the slot ends failed with those problems. A
revise_question in the last writer round goes to the reasoner when escalation is on; otherwise, and
at the code gen limit, the slot ends needs_review with the reason. A slot ends drafted only after a
passing verification and a pass review. If the verifier is unavailable (down, timed out, garbage),
the slot ends needs_review without code gen retries.

The example gives codegen max_output_tokens 3000, far more than a single value needs: the reply is a
whole program escaped inside JSON, often one solution per part, and reasoning models count their
reasoning tokens against the same limit.

Verifier modes (VERIFIER_MODE):
  service      POST /run to VERIFIER_URL with the bearer token VERIFIER_TOKEN; required on hosted profiles
  subprocess   runs the same runner next to the worker, for development only
VERIFIER_URL is required in service mode. The service itself, its flags and its token are described
under "Verifier service" above; build and run it exactly as shown there (docker build -f
deploy/verifier.Dockerfile, run with --network none and VERIFIER_TOKEN set).

Verifier program contract: Python 3.12, standard library plus numpy and sympy, no input; the last
line of stdout is one JSON object: {"answer": v}, {"parts": [v, ...]}, {"option_index": n,
"answer": v} for a computational MCQ, or {"unsupported": true} when no program can solve it. Output
is bounded by the verifier limits.
The verifier extra (pip install -e "backend[dev,openai,s3,verifier]") installs sympy for the
subprocess mode and for tests; the image installs its own pinned copy.

Verifier service
----------------

Verifier programs run in a separate service built from deploy/verifier.Dockerfile: python:3.12-slim
with pinned numpy and sympy, tini and two files (runner.py, service.py); no secrets. Build it from
the repository root and run it with networking off, a read-only root, a size-capped /tmp, a memory
cap and a restart policy:

    docker build -f deploy/verifier.Dockerfile -t tribunal-verifier .
    docker run --network none --read-only --memory 2g --tmpfs /tmp:rw,size=64m,mode=1777 \
        --restart on-failure -e VERIFIER_TOKEN tribunal-verifier

The memory cap bounds everything a run holds at once: RLIMIT_AS limits each process, but not System V
shared memory a program has detached. On Cloudflare the container's instance size plays this role.

The service (python -m tribunal.verifier.service, port 8080) has one route, POST /run, with body
{"program": "...", "limits": {...}} (program at most 64 KB). It answers 200 with status, last_line
and stderr_tail; 400 for a bad body; 401 without the bearer token VERIFIER_TOKEN; 404 otherwise. The
service refuses to start without VERIFIER_TOKEN, since otherwise a program could queue further runs
through loopback. It clamps every limit to its own maximums, VERIFIER_MAX_CPU_SECONDS,
VERIFIER_MAX_WALL_SECONDS, VERIFIER_MAX_MEMORY_MB, VERIFIER_MAX_PROCESSES, VERIFIER_MAX_FILE_BYTES
and VERIFIER_MAX_OUTPUT_BYTES, which default to the verifier section of config/runtime.example.yaml.

The service starts as root only to run each program as the unprivileged sandbox user (no login
shell, no home; HOME is the run directory under /tmp), so a program cannot read the service's
environment, signal it or reach another run. It runs one program at a time: concurrent requests
wait their turn, up to the caller's own timeout. After each run, before the run directory is
removed, it kills every process of the sandbox user, then removes every System V IPC object and what
that user left in /tmp and /dev/shm; tini reaps the killed processes. Programs cannot create POSIX
message queues (RLIMIT_MSGQUEUE is 0).

The kill is one kill(-1, SIGKILL) from a forked helper holding the sandbox uid as its effective uid.
It signals every other process of that uid atomically, and forks with a pending SIGKILL fail, so an
empty scan after a helper that exited 0 means no process of the uid remains. Anything less ends in a
fail-closed exit (the container restarts), never in a clean result. The helper's real and saved uid
are a separate unused uid (10002), so no sandbox process can signal or stop it. Any error during the
cleanup, or a failed return to root after removing IPC objects, also exits the service, and the
restart policy starts a fresh container.

With --network none the service is reachable only inside the container's network namespace. The CI
job verifier-image enters it with nsenter to run tests/verifier_isolation, which skip unless
TRIBUNAL_VERIFIER_IMAGE_URL is set; the job fails if any of them is skipped. For development,
VERIFIER_MODE=subprocess runs the same runner next to the worker, without the sandbox user.

Job code takes verifier limits from AppContext.verifier, never from a stored paper snapshot's
verifier section, which is None for snapshots taken before that section existed.

Commands
--------

    tribunal check-config   validate settings and runtime configuration (exit 2 names each problem)
    tribunal db-upgrade     apply database migrations
    tribunal serve          run the HTTP API (HOST defaults to 127.0.0.1 on local/test, 0.0.0.0 on hosted profiles)
    tribunal worker         run the background job worker
    tribunal scan-text --config backend/config/runtime.example.yaml PATH...
                            report emoji in text files (exit 1 on findings)

Tests
-----

    pip install -e "backend[dev,openai,s3,verifier]"
    cd backend && pytest
    ruff check backend

tests/test_acceptance.py runs the whole first ticket through the HTTP API with an offline stub
provider and a fake OCR engine.

Timers
------

Paper clocks start when the server accepts the paper request (Paper.created_at), so time spent
waiting in the queue counts.
  first_question_seconds  ends when the first slot is drafted or needs review, after review
  total_seconds           ends when every slot has a visible outcome: drafted, needs_review,
                          evidence_gap or failed
Upload to searchable is measured separately: the documents list reports ready_at and
searchable_seconds (ready_at - created_at). ready_at moves forward when a book is re-indexed.

Pilot acceptance
----------------

CI uses simulated OCR and the stub provider. For acceptance, run on a machine with OCRmyPDF and
Tesseract and the deployed model:

    TRIBUNAL_LIVE_SCAN_PDF=/path/to/scanned-chapter.pdf \
    TRIBUNAL_LIVE_RUNTIME_CONFIG=/path/to/runtime.yaml \
    TRIBUNAL_LIVE_REVIEW_SHEET=/path/to/review-sheet.md \
    OPENAI_API_KEY=... pytest tests/test_live_acceptance.py -s

The test skips and names whatever is missing. It uses a temporary database and store, uploads the
scan, requires every page to be OCR text, generates and approves a three-question paper, and
writes a Markdown review sheet (default: under the pytest tmp dir; the path is printed). The sheet
lists each question, its answer and each cited page with the full cited passage. Because the
database is temporary, the reviewer checks each citation against that page of the source scan and
marks the sheet yes or no. A citation on the right page can still support a wrong answer, for
example when OCR misreads a symbol. The sheet holds an unreleased paper and its answer key: send
it only to the reviewer, through the channel used for exam material.

Not in this build
-----------------

The Anthropic provider, OpenAI embeddings, contents-page outlines, layout extraction,
progress streaming, legacy import and frontend integration.

## Container images

Both images are `linux/amd64`, built from the repository root, and run `tribunal serve` as a non-root user on port 8080 (`HOST=0.0.0.0`, `PORT=8080`).

- `deploy/api.Dockerfile`: the API and generation jobs. Includes the DejaVu Sans fonts and sets `PDF_FONT_REGULAR` and `PDF_FONT_BOLD` to them.
- `deploy/ingest.Dockerfile`: ingestion jobs with OCR (`ocrmypdf`, `tesseract-ocr`) and the same DejaVu Sans fonts and `PDF_FONT_*` variables as the API image (hosted profiles require them). Build argument `TESSERACT_LANGS` (default `"eng hin"`) lists one `tesseract-ocr-<lang>` package per entry.

```
docker build --platform linux/amd64 -f deploy/api.Dockerfile -t tribunal-api .
docker build --platform linux/amd64 -f deploy/ingest.Dockerfile --build-arg TESSERACT_LANGS="eng hin" -t tribunal-ingest .
```

No setting or secret is baked in. `APP_PROFILE`, `DATABASE_URL`, credentials and `RUNTIME_CONFIG` arrive as environment variables at container start. The runtime config files are copied to `/app/config`, so `RUNTIME_CONFIG=/app/config/runtime.example.yaml` is a valid value.
