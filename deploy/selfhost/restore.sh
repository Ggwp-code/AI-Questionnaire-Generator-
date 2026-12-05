#!/usr/bin/env bash
set -euo pipefail
# Restore a backup onto a machine whose volumes are empty, then start the whole stack.
if [ "$#" -ne 2 ]; then
  echo "usage: $0 <env-file> <backup-dir>" >&2
  exit 2
fi
ENV_FILE=$1
BACKUP=$2
REPO=$(cd "$(dirname "${BASH_SOURCE[0]}")/../.." && pwd)
dc() { docker compose -f "$REPO/deploy/selfhost/compose.yaml" --env-file "$ENV_FILE" "$@"; }

[ -f "$ENV_FILE" ] || { echo "env file not found: $ENV_FILE" >&2; exit 2; }
for f in db.dump storage.tgz manifest.txt; do
  [ -f "$BACKUP/$f" ] || { echo "missing $BACKUP/$f" >&2; exit 2; }
done
BACKUP=$(cd "$BACKUP" && pwd)

# Only the database first: migrate, api and worker must not touch an empty database before the restore.
dc up -d --wait db
tables=$(dc exec -T db psql -U tribunal -d tribunal -tA \
  -c "select count(*) from information_schema.tables where table_schema = 'public'")
if [ "$tables" != "0" ]; then
  echo "refusing to restore: the database is not empty ($tables tables)" >&2
  exit 1
fi
files=$(dc run --rm --no-deps -T -v tribunal_storage:/data/storage --entrypoint sh db \
  -c 'ls -A /data/storage | wc -l')
if [ "$files" != "0" ]; then
  echo "refusing to restore: the storage volume is not empty" >&2
  exit 1
fi

dc exec -T db pg_restore -U tribunal -d tribunal --no-owner --exit-on-error < "$BACKUP/db.dump"
# Streamed on stdin, not bind-mounted: Docker Desktop shares only some host paths with its VM.
dc run --rm --no-deps -T -v tribunal_storage:/data/storage --entrypoint sh db \
  -c 'tar xzf - -C /data/storage && chown -R 10010:10010 /data/storage' < "$BACKUP/storage.tgz"
dc up -d --build
echo "restored from $BACKUP; the stack is starting (migrations run first)"
