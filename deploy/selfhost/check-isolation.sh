#!/usr/bin/env bash
set -euo pipefail
# Prove from inside the running verifier that it reaches neither db, api nor the Internet.
if [ "$#" -ne 1 ]; then
  echo "usage: $0 <env-file>" >&2
  exit 2
fi
ENV_FILE=$1
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
[ -f "$ENV_FILE" ] || { echo "env file not found: $ENV_FILE" >&2; exit 2; }

docker compose -f "$REPO/deploy/selfhost/compose.yaml" --env-file "$ENV_FILE" \
  exec -T verifier python -c '
import socket, sys
bad = 0
for host, port in (("db", 5432), ("api", 8080), ("1.1.1.1", 443)):
    try:
        socket.create_connection((host, port), 3).close()
    except OSError:
        print("PASS %s:%d blocked" % (host, port))
    else:
        print("FAIL %s:%d reachable" % (host, port))
        bad = 1
try:
    socket.getaddrinfo("example.com", 443)
except OSError:
    print("PASS dns example.com:443 blocked")
else:
    print("FAIL dns example.com:443 resolves")
    bad = 1
sys.exit(bad)
'
