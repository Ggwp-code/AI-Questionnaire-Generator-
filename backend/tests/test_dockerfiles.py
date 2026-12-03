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
