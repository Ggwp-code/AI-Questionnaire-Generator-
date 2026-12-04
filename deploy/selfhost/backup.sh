#!/usr/bin/env bash
set -euo pipefail
# Back up the database and the uploaded files of a running stack. The env file is never copied.
if [ "$#" -ne 2 ]; then
  echo "usage: $0 <env-file> <out-dir>" >&2
  exit 2
fi
ENV_FILE=$1
OUT=$2
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
dc() { docker compose -f "$REPO/deploy/selfhost/compose.yaml" --env-file "$ENV_FILE" "$@"; }

[ -f "$ENV_FILE" ] || { echo "env file not found: $ENV_FILE" >&2; exit 2; }
mkdir -p "$OUT"
OUT=$(cd "$OUT" && pwd)
if [ -e "$OUT/db.dump" ] || [ -e "$OUT/storage.tgz" ]; then
  echo "refusing to overwrite an existing backup in $OUT" >&2
  exit 1
fi

dc exec -T db pg_dump -U tribunal -d tribunal -Fc > "$OUT/db.dump"
# The db image is reused as a small tar-capable container; the storage volume is mounted read-only.
dc run --rm --no-deps -T -v tribunal_storage:/data/storage:ro -v "$OUT":/out \
  --entrypoint tar db czf /out/storage.tgz -C /data/storage .
{
  echo "date_utc: $(date -u +%Y-%m-%dT%H:%M:%SZ)"
  echo "git_commit: $(git -C "$REPO" rev-parse HEAD 2>/dev/null || echo unknown)"
} > "$OUT/manifest.txt"
echo "backup written to $OUT (db.dump, storage.tgz, manifest.txt); keep the env file separately"
