import { describe, expect, it, vi } from "vitest";

// The Workers runtime module does not exist under Node; this stand-in keeps ctx and env as the real base class does.
vi.mock("cloudflare:workers", () => ({
  DurableObject: class {
    constructor(
      protected ctx: unknown,
      protected env: unknown,
    ) {}
  },
}));

import { CONTAINER_ENV_NAMES, containerEnv, VerifierContainer, VERIFIER_ENV_NAMES, type Env } from "../src/containers";
import { drainRequest, kindsForQueue, route, verifyRequest } from "../src/dispatch";
import worker from "../src/index";

type Call = { name: string; request: Request };

function fakeEnv(status = 200) {
  const calls: Call[] = [];
  const namespace = {
    getByName: (name: string) => ({
      fetch: async (request: Request) => {
        calls.push({ name, request });
        return Response.json({ processed: 0 }, { status });
      },
    }),
  };
  const env = {
    API_CONTAINER: namespace,
    INGEST_CONTAINER: namespace,
    VERIFIER_CONTAINER: namespace,
    INTERNAL_DISPATCH_TOKEN: "test-token",
    VERIFIER_SERVICE_TOKEN: "service-token",
  };
  return { env: env as unknown as Env, calls };
}

function verifyCall(headers: Record<string, string>, method = "POST", path = "/internal/verify/run") {
  return new Request<unknown, IncomingRequestCfProperties>(`https://gateway.test${path}`, {
    method,
    headers,
    body: method === "GET" ? undefined : JSON.stringify({ program: "print(1)", limits: {} }),
  });
}

function fakeContainerState() {
  const started: ContainerStartupOptions[] = [];
  const forwarded: Request[] = [];
  const container = {
    running: false,
    images: { base: "verifier-image" },
    start(options: ContainerStartupOptions) {
      started.push(options);
      container.running = true;
    },
    monitor: () => new Promise<void>(() => {}),
    setInactivityTimeout: async () => {},
    getTcpPort: () => ({
      fetch: async (input: Request | string) => {
        if (typeof input === "string") return new Response("Not found", { status: 404 }); // the readiness probe
        forwarded.push(input);
        return Response.json({ status: "ok", last_line: "{}", stderr_tail: "" });
      },
    }),
  };
  const ctx = { container, waitUntil: () => {}, blockConcurrencyWhile: (fn: () => unknown) => fn() };
  return { ctx: ctx as unknown as DurableObjectState, started, forwarded };
}

// Every secret and var the Worker can hold; the verifier container may see only its own two.
const FULL_WORKER_ENV = {
  DATABASE_URL: "postgresql://u:p@db/x",
  SIGNING_SECRET: "signing-secret",
  OPENAI_API_KEY: "provider-key",
  S3_SECRET_ACCESS_KEY: "s3-secret",
  CF_API_TOKEN: "cf-token",
  INTERNAL_DISPATCH_TOKEN: "test-token",
  VERIFIER_TOKEN: "test-token",
  VERIFIER_URL: "https://gateway.test/internal/verify",
  VERIFIER_MODE: "service",
  VERIFIER_SERVICE_TOKEN: "service-token",
  VERIFIER_POOL_SIZE: "4",
  VERIFIER_MAX_MEMORY_MB: "1024",
  API_POOL_SIZE: "2",
};

function fakeBatch(queue: string) {
  return { queue, messages: [], ackAll: vi.fn(), retryAll: vi.fn() };
}

async function runQueue(queue: string, status: number) {
  const { env, calls } = fakeEnv(status);
  const batch = fakeBatch(queue);
  await worker.queue(batch as unknown as MessageBatch, env);
  return { batch, calls };
}

describe("route", () => {
  it("separates internal, api and asset paths", () => {
    expect(route("/internal/drain")).toBe("internal");
    expect(route("/internal/verify/run")).toBe("verify");
    expect(route("/internal/verify")).toBe("internal");
    expect(route("/internal/verify/run/x")).toBe("internal");
    expect(route("/api/papers")).toBe("api");
    expect(route("/")).toBe("assets");
  });
});

describe("fetch", () => {
  it("answers 404 for a public /internal/drain request without reaching a container", async () => {
    const { env, calls } = fakeEnv();
    const request = new Request<unknown, IncomingRequestCfProperties>("https://gateway.test/internal/drain", {
      method: "POST",
      headers: { authorization: "Bearer test-token" },
      body: JSON.stringify({ kinds: ["ingest"], max_seconds: 10 }),
    });
    const response = await worker.fetch(request, env);
    expect(response.status).toBe(404);
    expect(calls).toHaveLength(0);
  });

  it("forwards /api/* to an API container from the pool", async () => {
    const { env, calls } = fakeEnv();
    const request = new Request<unknown, IncomingRequestCfProperties>("https://gateway.test/api/papers");
    const response = await worker.fetch(request, env);
    expect(response.status).toBe(200);
    expect(calls).toHaveLength(1);
    expect(calls[0].name).toMatch(/^api-[01]$/);
    expect(calls[0].request).toBe(request);
  });
});

describe("verify route", () => {
  it("forwards an authorized POST to a verifier container with the verifier's own token", async () => {
    const { env, calls } = fakeEnv();
    const response = await worker.fetch(verifyCall({ authorization: "Bearer test-token" }), env);
    expect(response.status).toBe(200);
    expect(calls).toHaveLength(1);
    const { name, request } = calls[0];
    expect(name).toMatch(/^verifier-[0-3]$/);
    expect(request.method).toBe("POST");
    expect(request.url).toBe("http://container/run");
    expect(request.headers.get("authorization")).toBe("Bearer service-token");
    expect(await request.json()).toEqual({ program: "print(1)", limits: {} });
  });

  it.each([
    ["no token", {}, "POST", "/internal/verify/run"],
    ["a wrong token", { authorization: "Bearer wrong-token" }, "POST", "/internal/verify/run"],
    ["the token with extra text", { authorization: "Bearer test-token2" }, "POST", "/internal/verify/run"],
    ["the verifier's own token", { authorization: "Bearer service-token" }, "POST", "/internal/verify/run"],
    ["GET with the token", { authorization: "Bearer test-token" }, "GET", "/internal/verify/run"],
    ["another /internal path with the token", { authorization: "Bearer test-token" }, "POST", "/internal/verify"],
    ["a longer /internal path with the token", { authorization: "Bearer test-token" }, "POST", "/internal/verify/run/x"],
  ])("answers 404 to %s without reaching a container", async (_label, headers, method, path) => {
    const { env, calls } = fakeEnv();
    const response = await worker.fetch(verifyCall(headers, method, path), env);
    expect(response.status).toBe(404);
    expect(calls).toHaveLength(0);
  });

  it.each([
    ["is not set", undefined],
    ["equals the dispatch token", "test-token"],
  ])("answers 503 and forwards nothing when VERIFIER_SERVICE_TOKEN %s", async (_label, serviceToken) => {
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    const { env, calls } = fakeEnv();
    (env as { VERIFIER_SERVICE_TOKEN?: string }).VERIFIER_SERVICE_TOKEN = serviceToken;
    const response = await worker.fetch(verifyCall({ authorization: "Bearer test-token" }), env);
    expect(response.status).toBe(503);
    expect(error).toHaveBeenCalledWith(expect.stringContaining("VERIFIER_SERVICE_TOKEN"));
    // A caller without the dispatch token still learns nothing about the configuration.
    expect((await worker.fetch(verifyCall({}), env)).status).toBe(404);
    expect(calls).toHaveLength(0);
    error.mockRestore();
  });

  it("answers 404 when the Worker has no dispatch token set", async () => {
    const { env, calls } = fakeEnv();
    delete (env as { INTERNAL_DISPATCH_TOKEN?: string }).INTERNAL_DISPATCH_TOKEN;
    for (const authorization of ["Bearer ", "Bearer undefined", ""]) {
      const response = await worker.fetch(verifyCall({ authorization }), env);
      expect(response.status).toBe(404);
    }
    expect(calls).toHaveLength(0);
  });
});

describe("VerifierContainer", () => {
  it("starts with internet disabled and only its allow-listed environment", async () => {
    const { ctx, started, forwarded } = fakeContainerState();
    const verifier = new VerifierContainer(ctx, FULL_WORKER_ENV as unknown as Env);
    const response = await verifier.fetch(verifyRequest(new ArrayBuffer(0), "service-token"));
    expect(response.status).toBe(200);
    expect(started).toHaveLength(1);
    const options = started[0];
    expect(options.enableInternet).toBe(false);
    expect(options.instance).toBe("standard-1");
    expect(options.image).toBe("verifier-image");
    expect(Object.keys(options.env ?? {}).every((name) => (VERIFIER_ENV_NAMES as readonly string[]).includes(name))).toBe(true);
    expect(options.env).toEqual({ VERIFIER_TOKEN: "service-token", VERIFIER_MAX_MEMORY_MB: "1024" });
    expect(forwarded.map((r) => r.url)).toEqual(["http://container/run"]);
  });

  it.each([
    ["is not set", { VERIFIER_SERVICE_TOKEN: undefined }],
    ["equals the dispatch token", { VERIFIER_SERVICE_TOKEN: "test-token" }],
  ])("does not start when VERIFIER_SERVICE_TOKEN %s", async (_label, override) => {
    const { ctx, started } = fakeContainerState();
    const verifier = new VerifierContainer(ctx, { ...FULL_WORKER_ENV, ...override } as unknown as Env);
    await expect(verifier.fetch(verifyRequest(new ArrayBuffer(0), "x"))).rejects.toThrow(/VERIFIER_SERVICE_TOKEN/);
    expect(started).toHaveLength(0);
  });
});

describe("queue", () => {
  it("acks the batch when the drain succeeds", async () => {
    const { batch, calls } = await runQueue("tribunal-ingestion", 200);
    expect(batch.ackAll).toHaveBeenCalledOnce();
    expect(batch.retryAll).not.toHaveBeenCalled();
    expect(calls.map((c) => c.name)).toEqual(["ingest-0"]);
  });

  it("retries the batch when the drain fails", async () => {
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    const { batch } = await runQueue("tribunal-generation", 500);
    expect(batch.retryAll).toHaveBeenCalledOnce();
    expect(batch.ackAll).not.toHaveBeenCalled();
    expect(error).toHaveBeenCalledWith(expect.stringContaining("500"));
    error.mockRestore();
  });

  it("sends the bearer token and the queue's kinds to the drain route", async () => {
    const { calls } = await runQueue("tribunal-generation", 200);
    expect(calls).toHaveLength(1);
    const { name, request } = calls[0];
    expect(name).toMatch(/^api-[01]$/);
    expect(request.method).toBe("POST");
    expect(request.url).toBe("http://container/internal/drain");
    expect(request.headers.get("authorization")).toBe("Bearer test-token");
    expect(await request.json()).toEqual({ kinds: ["generate_paper", "regenerate_slot"], max_seconds: 180 });
  });
});

describe("scheduled", () => {
  it("drains both kind groups once", async () => {
    const { env, calls } = fakeEnv();
    await worker.scheduled({} as ScheduledController, env);
    const drained = await Promise.all(
      calls.map(async (c) => [c.name.replace(/\d+$/, "N"), ((await c.request.json()) as { kinds: string[] }).kinds]),
    );
    expect(drained).toEqual(
      expect.arrayContaining([
        ["ingest-N", ["ingest"]],
        ["api-N", ["generate_paper", "regenerate_slot"]],
      ]),
    );
    expect(drained).toHaveLength(2);
  });

  it("fails the cron run when a drain fails", async () => {
    const error = vi.spyOn(console, "error").mockImplementation(() => {});
    const { env, calls } = fakeEnv(500);
    await expect(worker.scheduled({} as ScheduledController, env)).rejects.toThrow(/cron drain failed/);
    expect(calls).toHaveLength(2);
    expect(error).toHaveBeenCalledTimes(2);
    error.mockRestore();
  });
});

describe("dispatch helpers", () => {
  it("maps each queue to its job kinds and rejects an unknown queue", () => {
    expect(kindsForQueue("tribunal-ingestion")).toEqual(["ingest"]);
    expect(kindsForQueue("tribunal-generation")).toEqual(["generate_paper", "regenerate_slot"]);
    expect(() => kindsForQueue("other")).toThrow(/other/);
  });

  it("builds the drain request", async () => {
    const request = drainRequest(["ingest"], "t", 5);
    expect(request.headers.get("content-type")).toBe("application/json");
    expect(await request.json()).toEqual({ kinds: ["ingest"], max_seconds: 5 });
  });
});

describe("containerEnv", () => {
  it("passes only allow-listed names that are set", () => {
    const env = { DATABASE_URL: "postgresql://db", OPENAI_API_KEY: "k", API_POOL_SIZE: "2", UNLISTED_SECRET: "s" };
    expect(containerEnv(env, CONTAINER_ENV_NAMES)).toEqual({ DATABASE_URL: "postgresql://db", OPENAI_API_KEY: "k" });
    expect(containerEnv(env, ["DATABASE_URL"])).toEqual({ DATABASE_URL: "postgresql://db" });
  });
});
