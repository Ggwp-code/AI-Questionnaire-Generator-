import re
from pathlib import Path

DEPLOY = Path(__file__).resolve().parents[2] / "deploy"
RESERVED = {10001, 10002}  # verifier sandbox uid and its kill helper; RLIMIT_NPROC counts a uid kernel-wide


def uids(name: str) -> set[int]:
    return {int(u) for u in re.findall(r"--uid (\d+)", (DEPLOY / name).read_text(encoding="utf-8"))}


def test_verifier_image_holds_the_reserved_uid():
    assert 10001 in uids("verifier.Dockerfile")


def test_api_and_ingest_images_avoid_the_verifier_uids():
    for name in ("api.Dockerfile", "ingest.Dockerfile"):
        found = uids(name)
        assert found and not found & RESERVED, (name, found)


def text(name: str) -> str:
    return (DEPLOY / name).read_text(encoding="utf-8")


def test_ingest_extras_default_unchanged():
    t = text("ingest.Dockerfile")
    assert 'ARG PIP_EXTRAS="s3,postgres"' in t
    assert '"/src/backend[${PIP_EXTRAS}]"' in t


def test_images_own_the_storage_dir():
    for name in ("api.Dockerfile", "ingest.Dockerfile"):
        t = text(name)
        assert "mkdir -p /data/storage" in t, name
        assert "chown tribunal /data/storage" in t, name


def test_api_image_builds_frontend_without_dev_signin():
    t = text("api.Dockerfile")
    assert re.search(r"^FROM node:22\.\d+\.\d+-slim AS web", t, re.M)
    assert "npm ci" in t and "npm run build" in t
    assert re.search(r"COPY --from=web \S*/dist /app/frontend", t)
    assert "VITE_AUTH_MODE" not in t and "SERVE_FRONTEND_DIR" not in t


def test_dockerignore_sends_frontend_sources_only():
    lines = (DEPLOY.parent / ".dockerignore").read_text(encoding="utf-8").split()
    for rule in ("!frontend/", "frontend/node_modules", "frontend/dist", "frontend/**/.env*",
                 "frontend/**/*.env", "backend/**/.env*"):
        assert rule in lines, rule
