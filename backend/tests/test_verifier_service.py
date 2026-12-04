import glob
import json
import os
import platform
import signal
import subprocess
import sys
import tempfile
import threading
import time
from pathlib import Path

import httpx
import pytest
import yaml
from pydantic import SecretStr

from tribunal.verifier import runner, service
from tribunal.verifier.client import HttpVerifier
from tribunal.verifier.runner import Limits, run_program

LIMITS = Limits(cpu_seconds=2, wall_seconds=4, memory_mb=256, max_processes=64, max_file_bytes=65536, max_output_bytes=4096)
EXAMPLE = Path(__file__).parents[1] / "config" / "runtime.example.yaml"
SYS_EXIT = {"x86_64": 60, "aarch64": 93}.get(platform.machine())  # exits the calling thread only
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


def _leader_state(pid: int) -> str:
    with open(f"/proc/{pid}/status") as f:
        return f.read().split("State:\t")[1][0]


@pytest.mark.skipif(SYS_EXIT is None, reason="exit syscall number unknown for this machine")
def test_sandbox_scan_lists_a_process_whose_main_thread_exited():
    # The leader reads Z once its own thread exits, while another thread keeps the process running.
    program = (
        "import ctypes, threading, time\n"
        "threading.Thread(target=time.sleep, args=(30,)).start()\n"
        f"ctypes.CDLL(None).syscall({SYS_EXIT}, 0)\n"
    )
    proc = subprocess.Popen([sys.executable, "-c", program])
    try:
        deadline = time.monotonic() + 5
        while _leader_state(proc.pid) != "Z" and time.monotonic() < deadline:
            time.sleep(0.01)
        assert _leader_state(proc.pid) == "Z"
        assert proc.pid in service._sandbox_pids(os.getuid())
    finally:
        proc.kill()
        proc.wait()


# Subprocess snippets that run the sandbox cleanup with every root-only or dangerous call stubbed:
# no kill(-1) ever runs here, and _remove_ipc never touches this machine's IPC objects.
CLEANUP_PRELUDE = (
    "from tribunal.verifier import service\n"
    "def boom(*args):\n"
    "    raise OSError('injected failure')\n"
    "service.KILL_DEADLINE_SECONDS = 0.2\n"
    "service._send_kill = lambda uid, gid: None\n"
    "service._remove_ipc = lambda uid: None\n"
)


def _cleanup(stubs: str) -> subprocess.CompletedProcess:
    code = CLEANUP_PRELUDE + stubs + "service._clear_sandbox(2 ** 22 + 1, 2 ** 22 + 1)\n"
    return subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)


def test_cleanup_fails_closed_when_a_process_will_not_die():
    r = _cleanup("service._sandbox_pids = lambda uid: [2 ** 22 + 1]\n")  # beyond pid_max: never dies
    assert r.returncode == 1 and "not confirmed clean" in r.stderr


@pytest.mark.parametrize("confirmed, exit_code", [(True, 0), (False, 1)])
def test_an_empty_scan_counts_only_after_a_confirmed_kill(confirmed, exit_code):
    r = _cleanup(f"service._kill_all = lambda uid, gid, deadline: {confirmed}\nservice._sandbox_pids = lambda uid: []\n")
    assert r.returncode == exit_code, r.stderr
    assert ("not confirmed clean" in r.stderr) is (not confirmed)


@pytest.mark.parametrize(
    "stubs",
    [
        "import os\nos.fork = boom\n",  # the helper cannot be started
        "import os\nos.listdir = boom\n",  # /proc cannot be read
        "service._kill_all = lambda uid, gid, deadline: True\nservice._sandbox_pids = lambda uid: []\n"
        "service._remove_ipc = boom\n",  # IPC removal (for example the switch to the sandbox euid) fails
    ],
    ids=["fork", "proc", "ipc"],
)
def test_cleanup_errors_fail_closed(stubs):
    r = _cleanup(stubs)
    assert r.returncode == 1 and "injected failure" in r.stderr and "Traceback" not in r.stderr


def _crash(uid, gid):
    raise PermissionError("id switch failed")


def _die(uid, gid):
    os.kill(os.getpid(), signal.SIGKILL)


def _stop(uid, gid):
    os.kill(os.getpid(), signal.SIGSTOP)


def _stopped_or_zombie_children() -> list[int]:
    found = []
    for pid in os.listdir("/proc"):
        try:
            with open(f"/proc/{pid}/stat") as f:
                state, ppid = f.read().rsplit(")", 1)[1].split()[:2]
        except (OSError, ValueError):
            continue
        if int(ppid) == os.getpid() and state in "TtZ":
            found.append(int(pid))
    return found


# The helper's work (_send_kill) is stubbed: switching uid needs root, and a real kill(-1) as the
# test user's own uid would kill every process of that user.
@pytest.mark.parametrize(
    "send_kill, confirmed",
    [(lambda uid, gid: None, True), (_crash, False), (_die, False)],
    ids=["sent", "id_switch_failed", "helper_killed"],
)
def test_kill_is_confirmed_only_by_a_helper_that_exited_0(monkeypatch, send_kill, confirmed):
    monkeypatch.setattr(service, "_send_kill", send_kill)
    assert service._kill_all(2 ** 22 + 1, 2 ** 22 + 1, time.monotonic() + 5) is confirmed
    assert _stopped_or_zombie_children() == []


def test_a_stopped_helper_is_killed_and_reaped_at_the_deadline(monkeypatch):
    monkeypatch.setattr(service, "_send_kill", _stop)
    start = time.monotonic()
    assert service._kill_all(2 ** 22 + 1, 2 ** 22 + 1, start + 0.3) is False
    assert time.monotonic() - start < 3 and _stopped_or_zombie_children() == []


@pytest.mark.parametrize("token", [None, ""])
def test_service_refuses_to_start_without_a_token(token):
    env = {k: v for k, v in os.environ.items() if k != "VERIFIER_TOKEN"}
    if token is not None:
        env["VERIFIER_TOKEN"] = token
    r = subprocess.run([sys.executable, "-m", "tribunal.verifier.service"], env=env, capture_output=True, text=True,
                       timeout=10)
    assert r.returncode != 0 and "VERIFIER_TOKEN" in r.stderr


def test_program_is_chowned_before_its_directory_without_following_links(monkeypatch):
    calls = []

    def chown(path, uid, gid, *, follow_symlinks=True):
        calls.append(("dir" if os.path.isdir(path) else os.path.basename(path), follow_symlinks))

    monkeypatch.setattr(runner.os, "chown", chown)
    # Without root the switch to the user fails (an error result); only the chown calls matter here.
    run_program("print('{}')\n", LIMITS, user=(os.getuid(), os.getgid()))
    assert calls == [("program.py", False), ("dir", False)]


def test_after_run_comes_before_the_run_directory_is_removed():
    seen = []
    r = run_program(
        "import json, os\nprint(json.dumps(os.getcwd()))\n",
        LIMITS,
        after_run=lambda: seen.extend(glob.glob(os.path.join(tempfile.gettempdir(), "verifier-*"))),
    )
    cwd = json.loads(r.last_line)
    assert cwd in seen and not os.path.exists(cwd)


def test_posix_message_queues_cannot_be_created():
    # Queues outlive the run and cannot be listed without the mqueue mount, so none may exist.
    program = (
        "import ctypes, json, os\n"
        "libc = ctypes.CDLL(None)\n"
        "fd = libc.mq_open(b'/verifier-test-queue', os.O_CREAT | os.O_RDWR, 0o600, None)\n"
        "if fd >= 0:\n"
        "    libc.mq_unlink(b'/verifier-test-queue')  # leave nothing behind on this machine\n"
        "print(json.dumps({'answer': fd}))\n"
    )
    r = run_program(program, LIMITS)
    assert r.status == "ok" and json.loads(r.last_line)["answer"] == -1


def test_failed_return_to_root_fails_closed():
    code = (
        "import os\n"
        "from tribunal.verifier import service\n"
        "class NoLibc:\n"
        "    def __getattr__(self, name):\n"
        "        return lambda *args: 0\n"
        "service.ctypes.CDLL = lambda name: NoLibc()\n"  # never touch this machine's IPC objects
        "def seteuid(uid):\n"
        "    if uid == 0:\n"
        "        raise PermissionError(1, 'Operation not permitted')\n"
        "os.seteuid = seteuid\n"
        "service._remove_ipc(2 ** 22 + 1)\n"
    )
    r = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, timeout=10)
    assert r.returncode == 1 and "could not return to euid 0" in r.stderr and "Traceback" not in r.stderr



# Startup check against a fake root: the check judges owner and mode bits, so the test user can build every case.
FREE_ID = 2 ** 22 + 3  # no file here belongs to this uid or gid
CLEAN = {"tmp": 0o1777, "tmp/verifier-x": 0o777, "dev": 0o755, "dev/shm": 0o1777, "dev/mqueue": 0o1777,
         "proc": 0o777, "proc/1": 0o777, "sys": 0o777, "etc": 0o755, "var/tmp": 0o1755, "run/lock": 0o1755}
NEVER_NAMED = ("tmp", "tmp/verifier-x", "dev/shm", "dev/mqueue", "proc", "proc/1", "sys")


def _fake_root(root: Path, modes: dict[str, int]) -> str:
    for rel, mode in modes.items():
        (root / rel).mkdir(parents=True, exist_ok=True)
        (root / rel).chmod(mode)
    return str(root)


def test_startup_check_accepts_a_root_open_only_in_the_run_area(tmp_path):
    root = _fake_root(tmp_path, CLEAN)
    (tmp_path / "var" / "lock").symlink_to("../tmp")  # a link is not followed: its own mode bits mean nothing
    assert service.writable_outside_run_area(root, FREE_ID, FREE_ID) == []
    service.refuse_writable_outside_run_area(root, FREE_ID, FREE_ID)


@pytest.mark.parametrize("rel, kind, mode", [
    ("var/tmp", "dir", 0o1777),  # world-writable, as python:3.12-slim ships it
    ("run/lock", "dir", 0o1777),
    ("tmpx", "dir", 0o1777),  # a sibling named like the run area is not the run area
    ("srv/own", "owner", 0o500),  # owned by the sandbox uid, which can chmod it
    ("opt/shared", "group", 0o770),  # group-writable for the sandbox gid
    ("etc/open.conf", "file", 0o666),  # a world-writable file outlives the run as well
])
def test_startup_check_finds_what_the_sandbox_can_write_outside_the_run_area(tmp_path, rel, kind, mode):
    root = _fake_root(tmp_path, CLEAN)
    path = tmp_path / rel
    path.parent.mkdir(parents=True, exist_ok=True)
    if kind == "file":
        path.write_text("")
    else:
        path.mkdir(exist_ok=True)
    path.chmod(mode)
    uid = os.getuid() if kind == "owner" else FREE_ID  # the test user owns every path here
    gid = os.getgid() if kind == "group" else FREE_ID
    found = service.writable_outside_run_area(root, uid, gid)
    assert str(path) in found and not {f"{root}/{area}" for area in NEVER_NAMED} & set(found)
    if kind != "owner":
        assert found == [str(path)]
    path.chmod(0o700)


def test_startup_check_refuses_to_serve_in_one_line(tmp_path):
    root = _fake_root(tmp_path, {**CLEAN, "var/tmp": 0o1777})
    with pytest.raises(SystemExit) as exc:
        service.refuse_writable_outside_run_area(root, FREE_ID, FREE_ID)
    assert f"{root}/var/tmp" in str(exc.value) and "\n" not in str(exc.value)


@pytest.mark.skipif(os.geteuid() == 0, reason="root can list a directory with mode 000")
def test_startup_check_fails_closed_when_it_cannot_look(tmp_path):
    root = _fake_root(tmp_path, {**CLEAN, "hidden": 0o000})
    try:
        with pytest.raises(SystemExit, match="could not check"):
            service.refuse_writable_outside_run_area(root, FREE_ID, FREE_ID)
    finally:
        (tmp_path / "hidden").chmod(0o700)
