"""HTTP service that runs verifier programs; the verifier image's entry point.

Standard library and runner.py only: the image copies these two files alone. The server handles one
request at a time, so runs (and the cleanup after each) never overlap: RLIMIT_NPROC counts every
process of the sandbox uid, and the cleanup kills all of them. Concurrent requests wait their turn
in the listen queue, bounded by the caller's own timeout.
"""

from __future__ import annotations

import contextlib
import ctypes
import functools
import hmac
import json
import os
import pwd
import shutil
import signal
import stat
import sys
import tempfile
import time
from dataclasses import asdict
from http.server import BaseHTTPRequestHandler, HTTPServer

from tribunal.verifier.runner import Limits, run_program

SANDBOX_USER = "sandbox"
KILL_DEADLINE_SECONDS = 5
KILL_HELPER_UID = 10002  # unused in the image: real and saved uid of the cleanup's kill helper
MAX_PROGRAM_BYTES = 64 * 1024
MAX_BODY_BYTES = 8 * MAX_PROGRAM_BYTES  # JSON escapes can make program text up to six times longer
# The only places a program may write: the cleanup empties /tmp and /dev/shm of its files after every run, and
# no program can create a POSIX message queue in /dev/mqueue (every run has RLIMIT_MSGQUEUE 0).
RUN_AREA = ("tmp", "dev/shm", "dev/mqueue")
NOT_STORAGE = ("proc", "sys")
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


def _status(path: str) -> dict[str, str]:
    # errors="replace": a program can give itself a name that is not UTF-8.
    with open(path, errors="replace") as f:
        return dict(line.split(":\t", 1) for line in f.read().split("\n") if ":\t" in line)


def _live(task_status: str) -> bool:
    try:
        return _status(task_status).get("State", "Z")[:1] not in "ZX"
    except OSError:
        return False  # gone


def _sandbox_pids(uid: int) -> list[int]:
    """Live processes with `uid` among their user ids. A process is live while any of its threads
    is: the leader reads Z once its own thread exits even though other threads still run."""
    pids = []
    for name in os.listdir("/proc"):
        if not name.isdigit():
            continue
        try:
            if str(uid) not in _status(f"/proc/{name}/status").get("Uid", "").split():
                continue
            tids = os.listdir(f"/proc/{name}/task")
        except OSError:
            continue  # exited meanwhile
        if any(_live(f"/proc/{name}/task/{tid}/status") for tid in tids):
            pids.append(int(name))
    return pids


def _raise(error: OSError) -> None:
    raise error


def writable_outside_run_area(root: str, uid: int, gid: int) -> list[str]:
    """Directories and regular files under `root`, outside the run area, that a process with this uid and gid
    (and no other groups) could write or chmod. Judged by owner and mode bits: to the service, which runs as
    root, os.access allows everything."""
    skip = {os.path.join(root, rel) for rel in RUN_AREA + NOT_STORAGE}
    found = []
    for top, dirs, files in os.walk(root, onerror=_raise):
        dirs[:] = [name for name in dirs if os.path.join(top, name) not in skip]
        for path in [top, *(os.path.join(top, name) for name in files)]:
            st = os.lstat(path)  # links are not followed: their own mode bits grant nothing
            if (stat.S_ISDIR(st.st_mode) or stat.S_ISREG(st.st_mode)) and (
                st.st_uid == uid or st.st_mode & stat.S_IWOTH or (st.st_gid == gid and st.st_mode & stat.S_IWGRP)
            ):
                found.append(path)
    return sorted(found)


def refuse_writable_outside_run_area(root: str, uid: int, gid: int) -> None:
    """Exit before serving if a program could leave files where the cleanup does not look: on a writable root
    (Cloudflare, or a run without --read-only) they would outlive the run and reach later programs."""
    try:
        found = writable_outside_run_area(root, uid, gid)
    except OSError as exc:
        raise SystemExit(f"verifier: could not check what the sandbox user can write: {exc}") from None
    if found:
        listed = ", ".join(repr(path) for path in found[:20])
        raise SystemExit(f"verifier: the sandbox user can write outside /tmp, /dev/shm and /dev/mqueue: {listed}")


def _fail_closed(why: str) -> None:
    # The container stops (and restarts under its restart policy) rather than keep serving.
    print(f"verifier: {why}; exiting", file=sys.stderr, flush=True)
    os._exit(1)


def _send_kill(uid: int, gid: int) -> None:
    """Runs in the kill helper. Its effective uid is the sandbox uid, so it may signal every sandbox
    process; its real and saved uid are KILL_HELPER_UID, so no sandbox process may signal or stop it,
    and it cannot signal root's processes. kill(-1) skips the helper itself and PID 1 (tini)."""
    os.setgroups([])
    os.setresgid(gid, gid, gid)
    os.setresuid(KILL_HELPER_UID, uid, KILL_HELPER_UID)
    try:
        os.kill(-1, signal.SIGKILL)
    except ProcessLookupError:
        pass  # nothing left to signal


def _kill_all(uid: int, gid: int, deadline: float) -> bool:
    """SIGKILL every process of the sandbox uid with one kill(-1) from a forked helper. True only if
    the helper sent it and exited 0; a helper still running at the deadline (stopped, say) is killed
    and reaped here, which root can always do."""
    pid = os.fork()
    if pid == 0:
        code = 1
        try:
            _send_kill(uid, gid)
            code = 0
        finally:
            os._exit(code)
    while not (done := os.waitpid(pid, os.WNOHANG))[0]:
        if time.monotonic() > deadline:
            os.kill(pid, signal.SIGKILL)
            os.waitpid(pid, 0)
            return False
        time.sleep(0.001)
    return os.waitstatus_to_exitcode(done[1]) == 0


def _remove_ipc(uid: int) -> None:
    """Remove every System V IPC object; the service creates none. IPC_RMID needs the creator's uid
    or CAP_SYS_ADMIN, which a container lacks, so this acts as the sandbox user for the call."""
    ids = {}
    for kind in ("shm", "msg", "sem"):
        try:
            with open(f"/proc/sysvipc/{kind}") as f:
                ids[kind] = [int(line.split()[1]) for line in f.read().splitlines()[1:]]
        except FileNotFoundError:
            ids[kind] = []
    libc = ctypes.CDLL(None)
    ipc_rmid = 0
    os.seteuid(uid)
    try:
        for shmid in ids["shm"]:
            libc.shmctl(shmid, ipc_rmid, None)
        for msqid in ids["msg"]:
            libc.msgctl(msqid, ipc_rmid, None)
        for semid in ids["sem"]:
            libc.semctl(semid, 0, ipc_rmid)
    finally:
        try:
            os.seteuid(0)
        except OSError:
            _fail_closed("could not return to euid 0 after removing IPC objects")


def _clear_sandbox(uid: int, gid: int) -> None:
    """Kill every process of the sandbox uid, then remove the IPC objects and the files it left
    behind; runs before the run directory is removed. kill(-1) signals every process of the uid at
    once and a fork with SIGKILL pending fails, so an empty scan after a helper that exited 0 means
    none remains. Anything less, or any error here, ends the service instead of a clean result."""
    try:
        deadline = time.monotonic() + KILL_DEADLINE_SECONDS
        while True:
            killed = _kill_all(uid, gid, deadline)
            pids = _sandbox_pids(uid)
            if killed and not pids:
                break
            if time.monotonic() > deadline:
                _fail_closed(f"sandbox not confirmed clean (helper exited 0: {killed}, live: {pids})")
            time.sleep(0.01)
        _remove_ipc(uid)
        for top in (tempfile.gettempdir(), "/dev/shm"):
            with contextlib.suppress(FileNotFoundError):
                for entry in os.scandir(top):
                    if entry.stat(follow_symlinks=False).st_uid != uid:
                        continue
                    if entry.is_dir(follow_symlinks=False):
                        shutil.rmtree(entry.path, ignore_errors=True)
                    else:
                        os.unlink(entry.path)
    except Exception as exc:
        _fail_closed(f"sandbox cleanup failed: {type(exc).__name__}: {exc}")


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
        sandbox = self.server.sandbox
        cleanup = functools.partial(_clear_sandbox, *sandbox) if sandbox else None
        result = run_program(program, limits, user=sandbox, after_run=cleanup)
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
    if not os.environ.get("VERIFIER_TOKEN"):
        # Without it, a program could queue further runs through loopback.
        raise SystemExit("VERIFIER_TOKEN must be set: the verifier service refuses unauthenticated callers")
    if os.geteuid() != 0:
        raise SystemExit("the verifier service starts as root to run each program as the sandbox user")
    user = pwd.getpwnam(SANDBOX_USER)
    refuse_writable_outside_run_area("/", user.pw_uid, user.pw_gid)
    VerifierServer(("0.0.0.0", 8080), sandbox=(user.pw_uid, user.pw_gid)).serve_forever()


if __name__ == "__main__":
    main()
