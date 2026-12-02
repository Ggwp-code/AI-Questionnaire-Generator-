"""Run one untrusted Python program under hard resource limits.

Standard library only: the verifier image copies this file on its own.
"""

from __future__ import annotations

import os
import resource
import select
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Callable
from dataclasses import dataclass
from typing import Literal

STDERR_TAIL_BYTES = 2000


@dataclass(frozen=True)
class Limits:
    cpu_seconds: int
    wall_seconds: int
    memory_mb: int
    max_processes: int
    max_file_bytes: int
    max_output_bytes: int


@dataclass(frozen=True)
class RunResult:
    status: Literal["ok", "error", "timeout", "too_large"]
    last_line: str | None
    stderr_tail: str


def _apply_limits(limits: Limits, user: tuple[int, int] | None):
    def apply() -> None:
        resource.setrlimit(resource.RLIMIT_CORE, (0, 0))
        resource.setrlimit(resource.RLIMIT_CPU, (limits.cpu_seconds, limits.cpu_seconds))
        mem = limits.memory_mb * 1024 * 1024
        resource.setrlimit(resource.RLIMIT_AS, (mem, mem))
        resource.setrlimit(resource.RLIMIT_NPROC, (limits.max_processes, limits.max_processes))
        resource.setrlimit(resource.RLIMIT_FSIZE, (limits.max_file_bytes, limits.max_file_bytes))
        # No POSIX message queues: they outlive the run and cannot be listed without the mqueue mount.
        resource.setrlimit(resource.RLIMIT_MSGQUEUE, (0, 0))
        if user:
            # After the limits, before exec: the program never runs with the service's ids.
            os.setgroups([])
            os.setgid(user[1])
            os.setuid(user[0])

    return apply


def _kill_group(proc: subprocess.Popen) -> None:
    try:
        os.killpg(proc.pid, signal.SIGKILL)
    except ProcessLookupError:
        pass


def run_program(
    program: str,
    limits: Limits,
    python: str = sys.executable,
    user: tuple[int, int] | None = None,
    after_run: Callable[[], None] | None = None,
) -> RunResult:
    """`user` is (uid, gid) to run the program as; switching needs root (the verifier service).
    `after_run` is called once the program's process group is dead, before its directory is removed."""
    workdir = tempfile.mkdtemp(prefix="verifier-")
    try:
        path = os.path.join(workdir, "program.py")
        try:
            with open(path, "w", encoding="utf-8") as f:
                f.write(program)
        except UnicodeEncodeError:
            return RunResult("error", None, "program text is not valid UTF-8")
        if user:
            # Once the program is written, the file before its directory, never through a link: the
            # sandbox user owns nothing here while root still works inside.
            for owned in (path, workdir):
                os.chown(owned, *user, follow_symlinks=False)
        try:
            proc = subprocess.Popen(
                [python, "-I", "program.py"],
                cwd=workdir,
                # Thread pinning for numeric libraries, not secrets.
                env={
                    "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                    "HOME": workdir,
                    "OPENBLAS_NUM_THREADS": "1",
                    "OMP_NUM_THREADS": "1",
                    "MKL_NUM_THREADS": "1",
                },
                stdin=subprocess.DEVNULL,
                stdout=subprocess.PIPE,
                stderr=subprocess.PIPE,
                start_new_session=True,
                preexec_fn=_apply_limits(limits, user),  # noqa: PLW1509 - limits must be set in the child
            )
        except (OSError, subprocess.SubprocessError, ValueError) as exc:
            return RunResult("error", None, f"could not start program: {type(exc).__name__}: {exc}"[:STDERR_TAIL_BYTES])
        out = bytearray()
        err = b""
        status: str | None = None
        out_fd, err_fd = proc.stdout.fileno(), proc.stderr.fileno()
        open_fds = {out_fd, err_fd}
        deadline = time.monotonic() + limits.wall_seconds
        try:
            while open_fds:
                left = deadline - time.monotonic()
                if left <= 0:
                    status = "timeout"
                    break
                ready = select.select(list(open_fds), [], [], min(left, 0.2))[0]
                if not ready and proc.poll() is not None:
                    # Exited: keep a last write that landed after the select, then stop; whatever
                    # still holds the pipes is not ours to wait for.
                    ready = select.select(list(open_fds), [], [], 0)[0]
                    if not ready:
                        break
                for fd in ready:
                    chunk = os.read(fd, 65536)
                    if not chunk:
                        open_fds.discard(fd)
                    elif fd == out_fd:
                        out += chunk
                        if len(out) > limits.max_output_bytes:
                            status = "too_large"
                    else:
                        err = (err + chunk)[-STDERR_TAIL_BYTES:]
                if status:
                    break
            if status is None:
                try:
                    proc.wait(timeout=max(deadline - time.monotonic(), 0.01))
                except subprocess.TimeoutExpired:
                    status = "timeout"
        finally:
            # Close without waiting for EOF: an escaped grandchild may still hold the pipes.
            _kill_group(proc)
            proc.stdout.close()
            proc.stderr.close()
            proc.wait()
        stderr_tail = err.decode("utf-8", "replace")
        if status is None:
            status = "ok" if proc.returncode == 0 else "error"
        lines = out.decode("utf-8", "replace").splitlines()
        last = next((ln for ln in reversed(lines) if ln.strip()), None) if status == "ok" else None
        return RunResult(status, last, stderr_tail)  # type: ignore[arg-type]
    finally:
        if after_run:
            after_run()
        shutil.rmtree(workdir, ignore_errors=True)
