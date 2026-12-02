import re
from pathlib import Path

from tribunal.settings import Settings

ROOT = Path(__file__).resolve().parents[2]
# Named in the runbook ahead of the question pipeline branch, which adds them to Settings.
PLANNED = ["VERIFIER_MODE", "VERIFIER_URL", "VERIFIER_TOKEN"]


def test_runbook_names_every_hosted_setting():
    runbook = (ROOT / "docs" / "staging-runbook.md").read_text(encoding="utf-8")
    yaml_text = (ROOT / "backend" / "config" / "runtime.example.yaml").read_text(encoding="utf-8")
    names = {field.upper() for field in Settings.model_fields}
    names |= set(re.findall(r"TRIBUNAL_[A-Z_]+", yaml_text))
    names |= {"OPENAI_API_KEY", "API_POOL_SIZE", *PLANNED}
    names.discard("TRIBUNAL_ENV_FILE")
    missing = sorted(n for n in names if not re.search(rf"\b{n}\b", runbook))
    assert not missing, f"docs/staging-runbook.md does not name: {missing}"
