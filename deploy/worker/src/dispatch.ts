// Pure routing and drain helpers; index.ts wires them to bindings.

export function route(pathname: string): "api" | "verify" | "internal" | "assets" {
  if (pathname === "/internal/verify/run") return "verify";
  if (pathname === "/internal" || pathname.startsWith("/internal/")) return "internal";
  if (pathname.startsWith("/api/")) return "api";
  return "assets";
}

export function drainRequest(kinds: string[], token: string, maxSeconds: number): Request {
  return new Request("http://container/internal/drain", {
    method: "POST",
    headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
    body: JSON.stringify({ kinds, max_seconds: maxSeconds }),
  });
}

// True only for exactly `Bearer <token>` with a non-empty token; compares every byte, so timing does not
// reveal how much of a guess was right.
export function authorized(header: string | null, token: string | undefined): boolean {
  if (!token) return false;
  const given = new TextEncoder().encode(header ?? "");
  const expected = new TextEncoder().encode(`Bearer ${token}`);
  if (given.length !== expected.length) return false;
  let diff = 0;
  for (let i = 0; i < given.length; i++) diff |= given[i] ^ expected[i];
  return diff === 0;
}

// A buffered body is sent with a Content-Length, which the verifier's HTTP server needs. Only the body
// crosses: the caller's headers, including its dispatch token, stay at the gateway.
export function verifyRequest(body: ArrayBuffer, token: string): Request {
  return new Request("http://container/run", {
    method: "POST",
    headers: { authorization: `Bearer ${token}`, "content-type": "application/json" },
    body,
  });
}

export function kindsForQueue(queueName: string): string[] {
  switch (queueName) {
    case "tribunal-ingestion":
      return ["ingest"];
    case "tribunal-generation":
      return ["generate_paper", "regenerate_slot"];
    default:
      // an empty kinds list would drain every kind, so an unknown queue is an error
      throw new Error(`no job kinds are mapped to queue ${queueName}`);
  }
}
