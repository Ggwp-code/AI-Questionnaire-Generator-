import { ApiContainer, IngestContainer, SERVICE_TOKEN_PROBLEM, serviceToken, VerifierContainer, type Env } from "./containers";
import { authorized, drainRequest, kindsForQueue, route, verifyRequest } from "./dispatch";

export { ApiContainer, IngestContainer, VerifierContainer };

// Queue consumers and cron triggers get 15 minutes of wall time. A drain stops starting jobs after
// this many seconds but finishes the one it is running (OCR is capped at 600 s), after up to 60 s of
// container start: 60 + 180 + 600 = 840 s, 60 s inside the limit.
const DRAIN_MAX_SECONDS = 180;
const QUEUES = ["tribunal-ingestion", "tribunal-generation"];

function poolIndex(size: string | undefined, fallback: number): number {
  return Math.floor(Math.random() * Math.max(1, Math.floor(Number(size)) || fallback));
}

function apiContainer(env: Env) {
  return env.API_CONTAINER.getByName(`api-${poolIndex(env.API_POOL_SIZE, 2)}`);
}

// Each verifier runs one program at a time; the runbook explains the pool size.
function verifierContainer(env: Env) {
  return env.VERIFIER_CONTAINER.getByName(`verifier-${poolIndex(env.VERIFIER_POOL_SIZE, 4)}`);
}

async function drain(queue: string, env: Env): Promise<boolean> {
  const kinds = kindsForQueue(queue);
  const container = kinds.includes("ingest") ? env.INGEST_CONTAINER.getByName("ingest-0") : apiContainer(env);
  try {
    const response = await container.fetch(drainRequest(kinds, env.INTERNAL_DISPATCH_TOKEN ?? "", DRAIN_MAX_SECONDS));
    await response.body?.cancel();
    if (response.ok) return true;
    console.error(`drain for ${queue} failed with status ${response.status}`);
  } catch (error) {
    console.error(`drain for ${queue} failed:`, error);
  }
  return false;
}

export default {
  async fetch(request, env) {
    const where = route(new URL(request.url).pathname);
    if (where === "api") return apiContainer(env).fetch(request);
    // The backend's verifier calls; like the rest of /internal/*, a 404 to anyone without the dispatch token.
    const caller = request.headers.get("authorization");
    if (where === "verify" && request.method === "POST" && authorized(caller, env.INTERNAL_DISPATCH_TOKEN)) {
      const token = serviceToken(env);
      if (!token) {
        // The backend treats this like a verifier that is down: the slot ends needs_review.
        console.error(`not forwarding to the verifier: ${SERVICE_TOKEN_PROBLEM}`);
        return new Response("Verifier unavailable", { status: 503 });
      }
      return verifierContainer(env).fetch(verifyRequest(await request.arrayBuffer(), token));
    }
    // Every other /internal/* path is never public; every other path was already left to Static Assets.
    return new Response("Not found", { status: 404 });
  },

  async queue(batch, env) {
    if (await drain(batch.queue, env)) batch.ackAll();
    else batch.retryAll();
  },

  async scheduled(_controller, env) {
    const results = await Promise.all(QUEUES.map((queue) => drain(queue, env)));
    if (results.includes(false)) throw new Error("cron drain failed; see the log lines above");
  },
} satisfies ExportedHandler<Env>;
