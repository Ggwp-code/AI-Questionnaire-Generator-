"""HTTP service that runs verifier programs; the verifier image's entry point.

Standard library and runner.py only: the image copies these two files alone. The server handles one
request at a time, so runs (and the cleanup after each) never overlap: RLIMIT_NPROC counts every
process of the sandbox uid, and the cleanup kills all of them. Concurrent requests wait their turn
in the listen queue, bounded by the caller's own timeout.
"""

from __future__ import annotations

import contextlib
import hmac
import json
import os
import pwd
import shutil
import signal
import tempfile
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer

from tribunal.verifier.runner import Limits, run_program

SANDBOX_USER = "sandbox"
MAX_PROGRAM_BYTES = 64 * 1024
MAX_BODY_BYTES = 8 * MAX_PROGRAM_BYTES  # JSON escapes can make program text up to six times longer
# Equal to the verifier section of config/runtime.example.yaml.
DEFAULT_MAXIMA = {
    "cpu_seconds": 10,
    "wall_seconds": 20,
    "memory_mb": 1024,
    "max_processes": 16,
    "max_file_bytes": 1048576,
    "max_output_bytes": 65536,
}


def maxima() -> dict[str, int]:
    """Service maxima from VERIFIER_MAX_CPU_SECONDS, ..._PROCESSES, ..._OUTPUT_BYTES and so on."""
    return {
        name: int(os.environ.get("VERIFIER_MAX_" + name.upper().removeprefix("MAX_"), default))
        for name, default in DEFAULT_MAXIMA.items()
    }


def _clamped(requested: object, caps: dict[str, int]) -> Limits | None:
    if not isinstance(requested, dict):
        return None
    values = {}
    for name, cap in caps.items():
        value = requested.get(name, cap)
        if type(value) is not int or value < 1:
            return None
        values[name] = min(value, cap)
    return Limits(**values)


def _sandbox_pids(uid: int) -> list[int]:
    """Live processes with `uid` among their user ids; a zombie holds nothing and init reaps it."""
    pids = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            # errors="replace": a program can give itself a name that is not UTF-8.
            with open(f"/proc/{name}/status", errors="replace") as f:
                fields = dict(line.split(":\t", 1) for line in f.read().split("\n") if ":\t" in line)
        except OSError:
            continue  # exited meanwhile
        if fields.get("State", "Z")[:1] not in "ZX" and str(uid) in fields.get("Uid", "").split():
            pids.append(int(name))
    return pids


def _clear_sandbox(uid: int) -> None:
    """Kill every process of the sandbox uid (setsid and double-fork escapes included), then remove
    what it left in the shared temporary directories."""
    while pids := _sandbox_pids(uid):
        for pid in pids:
            with contextlib.suppress(ProcessLookupError):
                os.kill(pid, signal.SIGKILL)
        time.sleep(0.01)
    for top in (tempfile.gettempdir(), "/dev/shm"):
        with contextlib.suppress(FileNotFoundError):
            for entry in os.scandir(top):
                if entry.stat(follow_symlinks=False).st_uid != uid:
                    continue
                if entry.is_dir(follow_symlinks=False):
                    shutil.rmtree(entry.path, ignore_errors=True)
                else:
                    os.unlink(entry.path)


class _Handler(BaseHTTPRequestHandler):
    server: VerifierServer
    timeout = 10  # per socket read or write: a stalled client cannot hold the server for long

    def _not_found(self) -> None:
        self.send_error(404)

    do_GET = do_HEAD = do_PUT = do_PATCH = do_DELETE = do_OPTIONS = _not_found

    def do_POST(self) -> None:
        if self.path != "/run":
            return self.send_error(404)
        try:
            length = int(self.headers.get("Content-Length") or 0)
        except ValueError:
            return self.send_error(400)
        if not 0 <= length <= MAX_BODY_BYTES:
            return self.send_error(400)
        body = self.rfile.read(length)
        auth = self.server.auth
        if auth and not hmac.compare_digest(self.headers.get("Authorization", "").encode(), auth):
            return self.send_error(401)
        try:
            request = json.loads(body)
        except (ValueError, RecursionError):
            return self.send_error(400)
        if not isinstance(request, dict):
            return self.send_error(400)
        program = request.get("program")
        limits = _clamped(request.get("limits", {}), self.server.maxima)
        if (
            not isinstance(program, str)
            or len(program.encode("utf-8", "surrogatepass")) > MAX_PROGRAM_BYTES
            or limits is None
        ):
            return self.send_error(400)
        try:
            result = run_program(program, limits, user=self.server.sandbox)
        finally:
            if self.server.sandbox:
                _clear_sandbox(self.server.sandbox[0])
        payload = json.dumps(asdict(result)).encode()
        self.send_response(200)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(payload)))
        self.end_headers()
        self.wfile.write(payload)


class VerifierServer(HTTPServer):
    """`sandbox` is the (uid, gid) programs run as; None runs them as the service's own user (tests)."""

    def __init__(self, address: tuple[str, int], sandbox: tuple[int, int] | None = None):
        super().__init__(address, _Handler)
        token = os.environ.get("VERIFIER_TOKEN")
        self.auth = f"Bearer {token}".encode() if token else None
        self.maxima = maxima()
        self.sandbox = sandbox


def main() -> None:
    if os.geteuid() != 0:
        raise SystemExit("the verifier service starts as root to run each program as the sandbox user")
    user = pwd.getpwnam(SANDBOX_USER)
    VerifierServer(("0.0.0.0", 8080), sandbox=(user.pw_uid, user.pw_gid)).serve_forever()


if __name__ == "__main__":
    main()
