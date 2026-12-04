import re
from pathlib import Path

from tribunal.settings import Settings

ROOT = Path(__file__).resolve().parents[2]


def test_runbook_names_every_hosted_setting():
    runbook = (ROOT / "docs" / "staging-runbook.md").read_text(encoding="utf-8")
    yaml_text = (ROOT / "backend" / "config" / "runtime.example.yaml").read_text(encoding="utf-8")
    names = {field.upper() for field in Settings.model_fields}
    names |= set(re.findall(r"TRIBUNAL_[A-Z_]+", yaml_text))
    names |= {"OPENAI_API_KEY", "API_POOL_SIZE", "VERIFIER_POOL_SIZE", "VERIFIER_SERVICE_TOKEN"}
    ts = (ROOT / "deploy" / "worker" / "src" / "containers.ts").read_text(encoding="utf-8")
    names |= set(re.findall(r'"(VERIFIER_MAX_[A-Z_]+)"', ts))
    names.discard("TRIBUNAL_ENV_FILE")
    missing = sorted(n for n in names if not re.search(rf"\b{n}\b", runbook))
    assert not missing, f"docs/staging-runbook.md does not name: {missing}"


# Settings names a container deliberately never needs: the Cloudflare containers never use local storage.
NOT_FOR_CONTAINERS: set[str] = {"STORAGE_LOCAL_PERSISTENT"}


def test_container_allow_list_covers_settings():
    ts = (ROOT / "deploy" / "worker" / "src" / "containers.ts").read_text(encoding="utf-8")
    block = re.search(r"CONTAINER_ENV_NAMES = \[(.*?)\] as const", ts, re.S).group(1)
    allowed = set(re.findall(r'"([A-Z0-9_]+)"', block))
    needed = {field.upper() for field in Settings.model_fields} - NOT_FOR_CONTAINERS
    assert not needed - allowed, f"CONTAINER_ENV_NAMES in containers.ts lacks: {sorted(needed - allowed)}"
