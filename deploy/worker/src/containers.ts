import { DurableObject } from "cloudflare:workers";

export interface Env {
  API_CONTAINER: DurableObjectNamespace<ApiContainer>;
  INGEST_CONTAINER: DurableObjectNamespace<IngestContainer>;
  VERIFIER_CONTAINER: DurableObjectNamespace<VerifierContainer>;
  INTERNAL_DISPATCH_TOKEN?: string;
  VERIFIER_SERVICE_TOKEN?: string;
  API_POOL_SIZE?: string;
  VERIFIER_POOL_SIZE?: string;
}

// Every name tribunal.settings reads (Settings fields upper-cased, plus TRIBUNAL_ENV_FILE), and the
// credential and TRIBUNAL_* names that config/runtime.example.yaml reads. Nothing else reaches a container.
export const CONTAINER_ENV_NAMES = [
  "APP_PROFILE", "APP_NAME", "PUBLIC_BASE_URL", "INSTITUTION_NAME",
  "HOST", "PORT", "ALLOWED_ORIGINS",
  "DATABASE_URL", "DB_POOL_SIZE", "DB_MAX_OVERFLOW",
  "RUNTIME_CONFIG",
  "AUTH_MODE", "OIDC_ISSUER", "OIDC_AUDIENCE", "OIDC_JWKS_URL", "OIDC_REQUIRE_EMAIL_VERIFIED", "AUTH_JWT_HEADER",
  "ADMIN_EMAILS",
  "STORAGE_BACKEND", "STORAGE_LOCAL_ROOT", "S3_ENDPOINT_URL", "S3_REGION", "S3_BUCKET_UPLOADS", "S3_BUCKET_EXPORTS",
  "S3_ACCESS_KEY_ID", "S3_SECRET_ACCESS_KEY", "PRESIGN_TTL_SECONDS",
  "SIGNING_SECRET", "INTERNAL_DISPATCH_TOKEN",
  "JOB_NOTIFY", "CF_ACCOUNT_ID", "CF_API_TOKEN", "CF_QUEUE_INGESTION_ID", "CF_QUEUE_GENERATION_ID",
  "PDF_FONT_REGULAR", "PDF_FONT_BOLD", "PDF_FONT_FALLBACKS",
  "SERVE_FRONTEND_DIR", "LOG_LEVEL", "LOG_FORMAT", "ALLOW_STUB_PROVIDER",
  "TRIBUNAL_ENV_FILE",
  "OPENAI_API_KEY",
  "TRIBUNAL_WRITER_MODEL", "TRIBUNAL_REVIEWER_MODEL", "TRIBUNAL_REASONER_MODEL",
  "TRIBUNAL_OCR_LANGUAGE", "TRIBUNAL_WORKER_THREADS",
  "VERIFIER_MODE", "VERIFIER_URL", "VERIFIER_TOKEN",
] as const;

export function containerEnv(env: object, names: readonly string[]): Record<string, string> {
  const source = env as Record<string, unknown>;
  const picked: Record<string, string> = {};
  for (const name of names) {
    const value = source[name];
    if (typeof value === "string") picked[name] = value;
  }
  return picked;
}

// The verifier container's whole environment: its own token (from VERIFIER_SERVICE_TOKEN) and the limits
// that service.py reads. No other secret or var reaches it.
const VERIFIER_LIMIT_NAMES = [
  "VERIFIER_MAX_CPU_SECONDS", "VERIFIER_MAX_WALL_SECONDS", "VERIFIER_MAX_MEMORY_MB",
  "VERIFIER_MAX_PROCESSES", "VERIFIER_MAX_FILE_BYTES", "VERIFIER_MAX_OUTPUT_BYTES",
] as const;
export const VERIFIER_ENV_NAMES = ["VERIFIER_TOKEN", ...VERIFIER_LIMIT_NAMES] as const;

export const SERVICE_TOKEN_PROBLEM = "VERIFIER_SERVICE_TOKEN must be set and differ from INTERNAL_DISPATCH_TOKEN";

// The verifier's own token, or undefined when it is unset or is the dispatch token: a program that took over
// the verifier must not learn the token that drives job drains. Checked at start and before every forward.
export function serviceToken(env: Env): string | undefined {
  const token = env.VERIFIER_SERVICE_TOKEN;
  return token && token !== env.INTERNAL_DISPATCH_TOKEN ? token : undefined;
}

export function verifierEnv(env: Env): Record<string, string> {
  const token = serviceToken(env);
  if (!token) throw new Error(SERVICE_TOKEN_PROBLEM);
  // The Worker's own VERIFIER_TOKEN is the backend's copy of the dispatch token; it is never copied here.
  return { ...containerEnv(env, VERIFIER_LIMIT_NAMES), VERIFIER_TOKEN: token };
}

const PORT = 8080;
const READY_TIMEOUT_MS = 60_000;
// Longer than the longest job (OCR is capped at 600 s), so a job whose caller was cut off still finishes.
const INACTIVITY_TIMEOUT_MS = 15 * 60 * 1000;

// Follows https://developers.cloudflare.com/containers/get-started/ (Durable Object Container API).
abstract class TribunalContainer extends DurableObject<Env> {
  protected abstract readonly instance: "standard-1" | "standard-2";
  // PostgreSQL, object storage, the identity provider and the model provider are all outside.
  protected readonly enableInternet: boolean = true;
  private starting: Promise<void> | undefined;
  private monitoring: Promise<void> | undefined;

  constructor(ctx: DurableObjectState, env: Env) {
    super(ctx, env);
    const container = ctx.container;
    if (container?.running) {
      // A restarted Durable Object starts without a timeout.
      void ctx.blockConcurrencyWhile(() => container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS));
      this.observeExit();
    }
  }

  async fetch(request: Request): Promise<Response> {
    this.starting ??= this.startAndWaitForPort().finally(() => {
      this.starting = undefined;
    });
    await this.starting;

    const url = new URL(request.url);
    url.protocol = "http:";
    url.host = "container";
    const forwarded = new Request(url, request);
    forwarded.headers.delete("host");
    return this.ctx.container!.getTcpPort(PORT).fetch(forwarded);
  }

  private async startAndWaitForPort(): Promise<void> {
    const container = this.ctx.container!;
    if (!container.running) {
      container.start({
        image: container.images.base,
        instance: this.instance,
        enableInternet: this.enableInternet,
        env: this.startEnv(),
      });
    }
    this.observeExit();
    await container.setInactivityTimeout(INACTIVITY_TIMEOUT_MS);

    const port = container.getTcpPort(PORT);
    const deadline = Date.now() + READY_TIMEOUT_MS;
    while (Date.now() < deadline) {
      try {
        const response = await port.fetch("http://container/healthz", { signal: AbortSignal.timeout(1000) });
        await response.body?.cancel();
        if (this.isReady(response)) return;
      } catch {
        // Not listening yet.
      }
      await scheduler.wait(500);
    }
    throw new Error(`container did not answer /healthz on port ${PORT} within ${READY_TIMEOUT_MS / 1000} s`);
  }

  protected startEnv(): Record<string, string> {
    return containerEnv(this.env, CONTAINER_ENV_NAMES);
  }

  protected isReady(response: Response): boolean {
    return response.ok;
  }

  private observeExit(): void {
    if (this.monitoring) return;
    this.monitoring = this.ctx.container!.monitor()
      .then(() => console.log("container exited"))
      .catch((error: unknown) => console.error("container failed:", error))
      .finally(() => {
        this.monitoring = undefined;
      });
    this.ctx.waitUntil(this.monitoring);
  }
}

export class ApiContainer extends TribunalContainer {
  protected readonly instance = "standard-1";
}

export class IngestContainer extends TribunalContainer {
  protected readonly instance = "standard-2";
}

// Runs model-written programs (deploy/verifier.Dockerfile). enableInternet: false starts it without Internet
// access, and no outbound handler is registered, so nothing it sends leaves the container:
// https://developers.cloudflare.com/containers/api/durable-object-container/#start and
// https://developers.cloudflare.com/containers/configuration/outbound-traffic/
// standard-1 (4 GiB) holds a run at the 1024 MiB per-process cap with room for the service; see the runbook.
export class VerifierContainer extends TribunalContainer {
  protected readonly instance = "standard-1";
  protected readonly enableInternet = false;

  protected startEnv(): Record<string, string> {
    return verifierEnv(this.env);
  }

  // The service answers 404 to everything but POST /run, so any reply means it is listening.
  protected isReady(): boolean {
    return true;
  }
}
