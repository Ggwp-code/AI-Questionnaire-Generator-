import json
import os
import subprocess
import threading
import time
from pathlib import Path

import httpx
import pytest
import yaml
from pydantic import SecretStr

from tribunal.verifier import service
from tribunal.verifier.client import HttpVerifier
from tribunal.verifier.runner import Limits

LIMITS = Limits(cpu_seconds=2, wall_seconds=4, memory_mb=256, max_processes=64, max_file_bytes=65536, max_output_bytes=4096)
EXAMPLE = Path(__file__).parents[1] / "config" / "runtime.example.yaml"
MAX_ENV = {
    "cpu_seconds": "VERIFIER_MAX_CPU_SECONDS",
    "wall_seconds": "VERIFIER_MAX_WALL_SECONDS",
    "memory_mb": "VERIFIER_MAX_MEMORY_MB",
    "max_processes": "VERIFIER_MAX_PROCESSES",
    "max_file_bytes": "VERIFIER_MAX_FILE_BYTES",
    "max_output_bytes": "VERIFIER_MAX_OUTPUT_BYTES",
}


@pytest.fixture
def serve(monkeypatch):
    """Start an in-process service (programs run as the test user) with the given environment."""
    for name in ["VERIFIER_TOKEN", *MAX_ENV.values()]:
        monkeypatch.delenv(name, raising=False)
    servers = []

    def start(**env: str) -> str:
        for name, value in env.items():
            monkeypatch.setenv(name, value)
        server = service.VerifierServer(("127.0.0.1", 0))
        threading.Thread(target=server.serve_forever, daemon=True).start()
        servers.append(server)
        return f"http://127.0.0.1:{server.server_address[1]}"

    yield start
    for server in servers:
        server.shutdown()
        server.server_close()


def test_service_runs_a_program(serve):
    url = serve()
    r = HttpVerifier(url, None, LIMITS).run('print("noise")\nprint(\'{"answer": 42}\')\n')
    assert r.status == "ok" and r.last_line == '{"answer": 42}'
    body = httpx.post(f"{url}/run", json={"program": "raise ValueError('boom')\n"}).json()
    assert set(body) == {"status", "last_line", "stderr_tail"}
    assert body["status"] == "error" and body["last_line"] is None and "ValueError: boom" in body["stderr_tail"]


def test_service_rejects_bad_token_and_body(serve):
    url = serve(VERIFIER_TOKEN="s3cret-token")
    good = {"Authorization": "Bearer s3cret-token"}
    ok = {"program": "print('{}')"}
    assert httpx.post(f"{url}/run", json=ok).status_code == 401
    assert httpx.post(f"{url}/run", json=ok, headers={"Authorization": "Bearer wrong"}).status_code == 401
    bad = [
        b"not json",
        b"[]",
        b"[" * 100000,
        b'{"program": 1}',
        b'{"limits": {}}',
        json.dumps({"program": "x" * (64 * 1024 + 1)}).encode(),
        json.dumps({"program": "\u00e9" * 32769}).encode(),  # 32769 characters, 65538 UTF-8 bytes
        b'{"program": "", "limits": []}',
        b'{"program": "", "limits": null}',
        b'{"program": "", "limits": {"cpu_seconds": true}}',
        b'{"program": "", "limits": {"cpu_seconds": 0}}',
        b'{"program": "", "limits": {"wall_seconds": "5"}}',
    ]
    for body in bad:
        assert httpx.post(f"{url}/run", content=body, headers=good).status_code == 400, body[:40]
    assert httpx.get(f"{url}/run", headers=good).status_code == 404
    assert httpx.post(f"{url}/other", json=ok, headers=good).status_code == 404
    assert HttpVerifier(url, SecretStr("s3cret-token"), LIMITS).run("print('{}')\n").status == "ok"


def test_limits_are_clamped_to_the_service_maxima(serve):
    url = serve(VERIFIER_MAX_OUTPUT_BYTES="100", VERIFIER_MAX_WALL_SECONDS="1")
    generous = Limits(cpu_seconds=10, wall_seconds=30, memory_mb=256, max_processes=64, max_file_bytes=65536,
                      max_output_bytes=65536)
    client = HttpVerifier(url, None, generous)
    assert client.run("print('x' * 1000)\n").status == "too_large"
    start = time.monotonic()
    assert client.run("import time\ntime.sleep(10)\n").status == "timeout"
    assert time.monotonic() - start < 5


def test_maxima_come_from_the_environment_and_default_to_the_example_config(monkeypatch):
    for name in MAX_ENV.values():
        monkeypatch.delenv(name, raising=False)
    assert service.maxima() == yaml.safe_load(EXAMPLE.read_text())["verifier"]
    for i, name in enumerate(MAX_ENV.values(), start=1):
        monkeypatch.setenv(name, str(i))
    assert service.maxima() == {field: i for i, field in enumerate(MAX_ENV, start=1)}


def test_runs_one_at_a_time(serve):
    url = serve()
    program = "import json, time\nstart = time.time()\ntime.sleep(0.5)\nprint(json.dumps({'answer': [start, time.time()]}))\n"
    spans = []

    def call() -> None:
        spans.append(json.loads(HttpVerifier(url, None, LIMITS).run(program).last_line)["answer"])

    threads = [threading.Thread(target=call) for _ in range(2)]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    (_, first_end), (second_start, _) = sorted(spans)
    assert first_end <= second_start


def test_sandbox_scan_lists_live_processes_of_the_uid_only():
    proc = subprocess.Popen(["sleep", "30"])
    try:
        pids = service._sandbox_pids(os.getuid())
        assert proc.pid in pids and os.getpid() in pids and 1 not in pids
        proc.kill()
        deadline = time.monotonic() + 5
        # Killed but not yet reaped: a zombie holds nothing, so the scan must drop it.
        while proc.pid in service._sandbox_pids(os.getuid()) and time.monotonic() < deadline:
            time.sleep(0.01)
        assert proc.pid not in service._sandbox_pids(os.getuid())
    finally:
        proc.kill()
        proc.wait()
