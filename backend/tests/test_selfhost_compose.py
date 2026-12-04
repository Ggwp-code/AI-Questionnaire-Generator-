"""Static checks that pin the self-hosted compose layout (security and startup order)."""

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[2]
COMPOSE = ROOT / "deploy" / "selfhost" / "compose.yaml"
ENV_EXAMPLE = ROOT / "deploy" / "selfhost" / "env.example"

FIXED = {
    "APP_PROFILE": "production",
    "AUTH_MODE": "oidc",
    "AUTH_JWT_HEADER": "Cf-Access-Jwt-Assertion",
    "OIDC_REQUIRE_EMAIL_VERIFIED": "false",
    "STORAGE_BACKEND": "local",
    "STORAGE_LOCAL_PERSISTENT": "true",
    "STORAGE_LOCAL_ROOT": "/data/storage",
    "JOB_NOTIFY": "none",
    "VERIFIER_MODE": "service",
    "VERIFIER_URL": "http://verifier:8080",
    "RUNTIME_CONFIG": "/app/config/runtime.example.yaml",
    "PUBLIC_BASE_URL": "https://${PUBLIC_HOSTNAME:?PUBLIC_HOSTNAME is required}",
    "ALLOWED_ORIGINS": "https://${PUBLIC_HOSTNAME:?PUBLIC_HOSTNAME is required}",
}
VAR = re.compile(r"\$\{([A-Z_]+)(:\?[^}]*|:-[^}]*)?\}")


def _text():
    return COMPOSE.read_text()


def _compose():
    return yaml.safe_load(_text())


def _env(svc):
    return _compose()["services"][svc]["environment"]


def test_no_service_publishes_ports():
    for name, svc in _compose()["services"].items():
        assert "ports" not in svc, name


def test_network_layout():
    c = _compose()
    assert c["networks"]["data"]["internal"] is True
    assert c["networks"]["sandbox"]["internal"] is True
    assert not c["networks"]["egress"].get("internal")
    got = {n: sorted(s["networks"]) for n, s in c["services"].items()}
    assert got == {
        "db": ["data"],
        "migrate": ["data"],
        "api": ["data", "egress"],
        "worker": ["data", "egress", "sandbox"],
        "verifier": ["sandbox"],
        "cloudflared": ["egress"],
    }


def test_verifier_hardening():
    v = _compose()["services"]["verifier"]
    assert v["read_only"] is True
    assert "/tmp:rw,size=64m,mode=1777" in v["tmpfs"]
    assert v["mem_limit"] == "2g"
    assert v["restart"] == "on-failure"
    assert set(v["environment"]) == {"VERIFIER_TOKEN"}


def _plain(v):
    return re.sub(r":\?[^}]*", "", v)


def test_api_and_worker_share_settings():
    api, worker, migrate = _env("api"), _env("worker"), _env("migrate")
    assert worker == migrate
    # the worker image has no frontend, so only the API gets SERVE_FRONTEND_DIR
    assert "SERVE_FRONTEND_DIR" not in worker
    assert api == {**worker, "SERVE_FRONTEND_DIR": "/app/frontend"}
    for k, v in FIXED.items():
        assert api[k] == v, k
    exact = {
        "OIDC_ISSUER": "https://${ACCESS_TEAM}.cloudflareaccess.com",
        "OIDC_JWKS_URL": "https://${ACCESS_TEAM}.cloudflareaccess.com/cdn-cgi/access/certs",
        "OIDC_AUDIENCE": "${ACCESS_AUD}",
        "ADMIN_EMAILS": "${ADMIN_EMAILS}",
        "DATABASE_URL": "postgresql+psycopg://tribunal:${POSTGRES_PASSWORD}@db:5432/tribunal",
    }
    for k, v in exact.items():
        assert _plain(api[k]) == v, k
    for svc in ("api", "worker"):
        assert "storage:/data/storage" in _compose()["services"][svc]["volumes"]


def test_no_isolation_bypass():
    banned = {"network_mode", "privileged", "cap_add", "expose", "extra_hosts", "pid", "ipc",
              "userns_mode", "devices"}
    c = _compose()
    for name, svc in c["services"].items():
        assert not banned & set(svc), name
        assert not any("docker.sock" in str(v) for v in svc.get("volumes", [])), name
    assert c["services"]["cloudflared"]["networks"] == ["egress"]


def test_startup_order():
    s = _compose()["services"]
    for svc in ("api", "worker"):
        assert s[svc]["depends_on"]["migrate"]["condition"] == "service_completed_successfully"
    assert s["migrate"]["depends_on"]["db"]["condition"] == "service_healthy"
    assert s["migrate"]["restart"] == "no"


def test_required_variables_fail_fast():
    found = {}
    for m in VAR.finditer(_text()):
        found.setdefault(m.group(1), set()).add(m.group(2) or "")
    for name, forms in found.items():
        assert any(f.startswith(":?") for f in forms), name


def test_env_example_matches_compose():
    names = {m.group(1) for m in VAR.finditer(_text())}
    lines = [
        ln for ln in ENV_EXAMPLE.read_text().splitlines() if ln.strip() and not ln.startswith("#")
    ]
    assert all(ln.endswith("=") and ln.count("=") == 1 for ln in lines), lines
    assert {ln[:-1] for ln in lines} == names


def test_compose_config_validates(tmp_path):
    if not shutil.which("docker"):
        pytest.skip("docker not installed")
    names = {m.group(1) for m in VAR.finditer(_text())}
    env = tmp_path / "env"
    env.write_text("".join(f"{n}=dummy\n" for n in sorted(names)))
    r = subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE), "--env-file", str(env), "config", "-q"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr


SELFHOST = ROOT / "deploy" / "selfhost"
SCRIPTS = ["backup.sh", "restore.sh", "check-isolation.sh"]
RUNBOOK = ROOT / "docs" / "selfhost-runbook.md"


@pytest.mark.parametrize("name", SCRIPTS)
def test_scripts_parse(name):
    path = SELFHOST / name
    assert path.is_file(), name
    lines = path.read_text().splitlines()
    assert lines[0].startswith("#!") and "bash" in lines[0]
    assert "set -euo pipefail" in lines[:6]
    assert subprocess.run(["bash", "-n", str(path)]).returncode == 0
    r = subprocess.run(["bash", str(path)], capture_output=True, text=True, stdin=subprocess.DEVNULL)
    assert r.returncode != 0
    assert "usage" in r.stderr.lower()


def test_scripts_never_copy_the_env_file():
    for name in SCRIPTS:
        text = (SELFHOST / name).read_text()
        assert 'cp "$ENV_FILE"' not in text and "cat \"$ENV_FILE\"" not in text, name
        assert "--env-file" in text, name


def test_runbook_covers_the_operation():
    assert RUNBOOK.is_file()
    text = RUNBOOK.read_text()
    names = [ln[:-1] for ln in ENV_EXAMPLE.read_text().splitlines()
             if ln.strip() and not ln.startswith("#")]
    for n in names + SCRIPTS + [
        "app.happypaperfinds.fyi",
        "Google",
        "One-time PIN",
        "Allow",
        "https://<team>.cloudflareaccess.com/cdn-cgi/access/callback",
        "http://api:8080",
        "openssl rand -hex 32",
        "chmod 600",
    ]:
        assert n in text, n


OVERRIDE = SELFHOST / "stub.override.yaml"
EXAMPLE_CFG = ROOT / "backend" / "config" / "runtime.example.yaml"
STUB_CFG = SELFHOST / "runtime.stub.yaml"


def test_stub_runtime_config_is_the_example_with_stub_provider():
    want = EXAMPLE_CFG.read_text()
    want = re.sub(r"^  openai: \{kind: openai.*$", "  stub: {kind: stub, max_concurrent: 4, timeout_seconds: 120}",
                  want, flags=re.M)
    want = want.replace("provider: openai", "provider: stub")
    assert STUB_CFG.read_text() == want


def test_stub_runtime_config_loads_with_every_role_on_stub(monkeypatch, tmp_path):
    from tribunal.runtime_config import load_runtime_config

    for n in ("TRIBUNAL_WRITER_MODEL", "TRIBUNAL_REVIEWER_MODEL", "TRIBUNAL_REASONER_MODEL"):
        monkeypatch.setenv(n, "m")
    # prompt paths resolve beside the config file, as they do in the image
    shutil.copy(STUB_CFG, tmp_path / STUB_CFG.name)
    (tmp_path / "prompts").symlink_to(EXAMPLE_CFG.parent / "prompts")
    cfg = load_runtime_config(tmp_path / STUB_CFG.name).config
    assert {r.provider for r in cfg.roles.values()} == {"stub"}
    assert cfg.providers["stub"].kind == "stub"


def test_stub_override_config(tmp_path):
    if not shutil.which("docker"):
        pytest.skip("docker not installed")
    names = {m.group(1) for m in VAR.finditer(_text())}
    env = tmp_path / "env"
    env.write_text("".join(f"{n}=dummy\n" for n in sorted(names)))
    r = subprocess.run(
        ["docker", "compose", "-f", str(COMPOSE), "-f", str(OVERRIDE), "--env-file", str(env),
         "config", "--format", "json"],
        capture_output=True,
        text=True,
    )
    assert r.returncode == 0, r.stderr
    s = json.loads(r.stdout)["services"]
    for svc in ("api", "worker", "migrate"):
        assert s[svc]["environment"]["RUNTIME_CONFIG"] == "/app/config/runtime.stub.yaml", svc
        assert s[svc]["environment"]["ALLOW_STUB_PROVIDER"] == "true", svc
        assert any(v["target"] == "/app/config/runtime.stub.yaml" and v.get("read_only")
                   for v in s[svc]["volumes"]), svc
    for svc in ("verifier", "db", "cloudflared"):
        assert "ALLOW_STUB_PROVIDER" not in s[svc].get("environment", {}), svc
        assert not any("runtime.stub" in str(v) for v in s[svc].get("volumes", [])), svc
