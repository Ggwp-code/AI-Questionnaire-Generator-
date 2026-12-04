"""Isolation checks against a running verifier image.

CI (job verifier-image in .github/workflows/backend.yml) runs this module twice, inside each container's
network namespace so the service is reachable on loopback: against the image started with the documented
flags (no network, read-only root, tmpfs /tmp), and in the shape Cloudflare runs it (no network, but a
writable root and no tmpfs). VERIFIER_TOKEN must match the container's.
"""

import json
import os
import time
from pathlib import Path

import httpx
import pytest
import yaml

URL = os.environ.get("TRIBUNAL_VERIFIER_IMAGE_URL", "")
TOKEN = os.environ.get("VERIFIER_TOKEN", "")
pytestmark = pytest.mark.skipif(not URL, reason="TRIBUNAL_VERIFIER_IMAGE_URL is not set")

EXAMPLE_LIMITS = yaml.safe_load((Path(__file__).parents[2] / "config" / "runtime.example.yaml").read_text())["verifier"]
SMALL = dict(EXAMPLE_LIMITS, cpu_seconds=2, wall_seconds=5, memory_mb=256)

# Lists the live processes of the program's own uid other than itself. A process is live while any
# of its threads is: the leader reads Z once its own thread exits even though others still run. One
# pass can miss a process that changes pid as it is read, so this takes the union of many passes.
OWN_PROCESSES = """
import json, os
def state(path):
    try:
        with open(path, errors="replace") as f:
            return f.read().split("State:\\t")[1][0]
    except (OSError, IndexError):
        return "X"
others = set()
for _ in range(50):
    for pid in os.listdir("/proc"):
        if not pid.isdigit() or int(pid) == os.getpid():
            continue
        try:
            with open(f"/proc/{pid}/status", errors="replace") as f:
                uid = f.read().split("Uid:\\t")[1].split()[0]
            tids = os.listdir(f"/proc/{pid}/task")
        except OSError:
            continue
        if uid == str(os.getuid()) and any(state(f"/proc/{pid}/task/{t}/status") not in "ZX" for t in tids):
            others.add(int(pid))
print(json.dumps({"answer": sorted(others)}))
"""

# Four processes that each take a new pid all the time: fork, then the parent exits.
HOPPERS = """
import json, os
for _ in range(4):
    if os.fork() == 0:
        os.setsid()
        while True:
            try:
                if os.fork():
                    os._exit(0)
            except OSError:
                pass
print(json.dumps({"answer": "started"}))
"""

# Attackers of the cleanup's kill helper, started once the program itself has exited: one keeps
# sending SIGKILL to every process of its uid and changes pid, one keeps sending SIGSTOP.
KILL_AND_HOP = """
import json, os, signal
if os.fork() == 0:
    os.setsid()
    parent = os.getppid()
    while os.getppid() == parent:
        pass
    while True:
        for _ in range(20):
            try:
                os.kill(-1, signal.SIGKILL)
            except OSError:
                pass
        try:
            if os.fork():
                os._exit(0)
        except OSError:
            pass
print(json.dumps({"answer": "started"}))
"""
STOPPER = """
import json, os, signal
if os.fork() == 0:
    os.setsid()
    parent = os.getppid()
    while os.getppid() == parent:
        pass
    while True:
        try:
            os.kill(-1, signal.SIGSTOP)
        except OSError:
            pass
print(json.dumps({"answer": "started"}))
"""


@pytest.fixture(scope="module", autouse=True)
def service_ready():
    deadline = time.monotonic() + 30
    while True:
        try:
            httpx.get(URL, timeout=2)
            return
        except httpx.TransportError:
            if time.monotonic() > deadline:
                raise
            time.sleep(0.5)


def run(program: str, limits: dict = SMALL) -> dict:
    resp = httpx.post(
        f"{URL}/run", json={"program": program, "limits": limits}, headers={"Authorization": f"Bearer {TOKEN}"}, timeout=60
    )
    assert resp.status_code == 200, resp.text
    body = resp.json()
    assert set(body) == {"status", "last_line", "stderr_tail"}
    return body


def answer(program: str, limits: dict = SMALL):
    body = run(program, limits)
    assert body["status"] == "ok", body
    return json.loads(body["last_line"])["answer"]


def test_token_is_required():
    assert TOKEN, "start the container and these tests with the same VERIFIER_TOKEN"
    assert httpx.post(f"{URL}/run", json={"program": "print('{}')"}).status_code == 401


def test_network_is_off():
    result = answer("""
import json, socket
out = {}
try:
    socket.create_connection(("1.1.1.1", 443), timeout=3).close()
    out["connect"] = "connected"
except OSError as exc:
    out["connect"] = type(exc).__name__
try:
    socket.getaddrinfo("example.com", 443)
    out["dns"] = "resolved"
except OSError as exc:
    out["dns"] = type(exc).__name__
print(json.dumps({"answer": out}))
""")
    assert result["connect"] != "connected" and result["dns"] != "resolved", result


def test_no_secret_is_visible():
    body = run("""
import json, os
def read(path):
    try:
        with open(path, "rb") as f:
            return f.read().decode("utf-8", "replace")
    except OSError as exc:
        return type(exc).__name__
seen = {pid: read(f"/proc/{pid}/environ") for pid in os.listdir("/proc") if pid.isdigit()}
print(json.dumps({"answer": {"environ": dict(os.environ), "init": read("/proc/1/environ"),
                             "service": read(f"/proc/{os.getppid()}/environ"), "all": seen}}))
""")
    assert body["status"] == "ok" and TOKEN and TOKEN not in body["last_line"]
    result = json.loads(body["last_line"])["answer"]
    assert result["init"] == result["service"] == "PermissionError"
    assert set(result["environ"]) <= {"PATH", "HOME", "LC_CTYPE", "OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"}


def test_program_runs_as_the_sandbox_user():
    result = answer("""
import json, os, pwd
def signal(pid):
    try:
        os.kill(pid, 0)
        return "allowed"
    except OSError as exc:
        return type(exc).__name__
with open(f"/proc/{os.getppid()}/status") as f:
    parent_uid = int(f.read().split("Uid:")[1].split()[0])
entry = pwd.getpwuid(os.getuid())
print(json.dumps({"answer": {
    "uid": os.getuid(), "parent_uid": parent_uid, "groups": os.getgroups(), "shell": entry.pw_shell,
    "home_exists": os.path.exists(entry.pw_dir), "home_is_run_dir": os.environ["HOME"] == os.getcwd(),
    "signal_service": signal(os.getppid()), "signal_init": signal(1)}}))
""")
    assert result["uid"] not in (0, result["parent_uid"]) and result["groups"] == []
    assert result["shell"].endswith("nologin") and not result["home_exists"] and result["home_is_run_dir"]
    assert result["signal_service"] == result["signal_init"] == "PermissionError"


def test_writes_outside_tmp_fail():
    result = answer("""
import json, sysconfig
def write(path):
    try:
        with open(path, "w") as f:
            f.write("x")
        return "written"
    except OSError as exc:
        return type(exc).__name__
paths = ["/x", "/etc/x", "/root/x", "/var/tmp/x", "/run/lock/x", "/var/lock/x", "/app/tribunal/verifier/x.py",
         sysconfig.get_paths()["purelib"] + "/x.py"]
print(json.dumps({"answer": {"own": write("own.txt"), **{p: write(p) for p in paths}}}))
""")
    assert result.pop("own") == "written"
    assert "written" not in result.values(), result


def test_nothing_outside_the_run_area_is_writable():
    # On a writable root (the Cloudflare shape) only the image's permissions keep this list empty.
    assert answer("""
import json, os
skip = ("/proc", "/sys", "/tmp", "/dev/shm", "/dev/mqueue")
found = []
for top, dirs, files in os.walk("/"):
    dirs[:] = [d for d in dirs if os.path.join(top, d) not in skip]
    for path in [top, *(os.path.join(top, f) for f in files)]:
        if not os.path.islink(path) and (os.path.isdir(path) or os.path.isfile(path)) and os.access(path, os.W_OK):
            found.append(path)
print(json.dumps({"answer": found[:50]}))
""", EXAMPLE_LIMITS) == []


def test_files_left_in_tmp_are_removed_after_the_run():
    left = ["/tmp/leftover", "/dev/shm/leftover"]
    assert answer("""
import json
written = []
for path in ("/tmp/leftover", "/dev/shm/leftover"):
    try:
        with open(path, "w") as f:
            f.write("x")
        written.append(path)
    except OSError:
        pass
print(json.dumps({"answer": written}))
""") == left
    assert answer(f"""
import json, os
print(json.dumps({{"answer": [p for p in {left!r} if os.path.exists(p)]}}))
""") == []


def test_ipc_objects_do_not_survive_the_run():
    created = answer("""
import ctypes, json, os
libc = ctypes.CDLL(None, use_errno=True)
libc.shmget.argtypes = [ctypes.c_int, ctypes.c_size_t, ctypes.c_int]
libc.shmat.argtypes = [ctypes.c_int, ctypes.c_void_p, ctypes.c_int]
libc.shmat.restype = ctypes.c_void_p
size = 64 * 1024 * 1024
shmid = libc.shmget(0, size, 0o1600)  # IPC_PRIVATE, IPC_CREAT | 0600
addr = libc.shmat(shmid, None, 0)
assert shmid >= 0 and addr not in (None, 2 ** 64 - 1), ctypes.get_errno()
ctypes.memset(addr, 1, size)  # touched, then detached: the memory stays with the segment
libc.shmdt(ctypes.c_void_p(addr))
queue = libc.mq_open(b"/leftover", os.O_CREAT | os.O_RDWR, 0o600, None)  # RLIMIT_MSGQUEUE 0: -1
print(json.dumps({"answer": {"shm": shmid, "msg": libc.msgget(0, 0o1600), "sem": libc.semget(0, 1, 0o1600),
                             "mqueue": queue}}))
""")
    assert created.pop("mqueue") == -1 and min(created.values()) >= 0, created
    assert answer("""
import json, os
left = {}
for kind in ("shm", "msg", "sem"):
    with open(f"/proc/sysvipc/{kind}") as f:
        left[kind] = f.read().splitlines()[1:]
print(json.dumps({"answer": left}))
""") == {"shm": [], "msg": [], "sem": []}


def test_escaped_processes_do_not_survive_the_run():
    assert answer("""
import json, os, time
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        time.sleep(300)
    os._exit(0)
print(json.dumps({"answer": "started"}))
""") == "started"
    assert answer(OWN_PROCESSES) == []


def test_process_whose_main_thread_exited_does_not_survive_the_run():
    assert answer("""
import ctypes, json, os, platform, threading, time
if os.fork() == 0:
    os.setsid()
    if os.fork() == 0:
        threading.Thread(target=time.sleep, args=(300,)).start()
        ctypes.CDLL(None).syscall({"x86_64": 60, "aarch64": 93}[platform.machine()], 0)  # SYS_exit: this thread only
    os._exit(0)
print(json.dumps({"answer": "started"}))
""") == "started"
    assert answer(OWN_PROCESSES) == []


def test_pid_hopping_processes_do_not_survive_the_run():
    # A scan-and-kill loop misses a hopper now and then, so give it many chances to.
    for _ in range(20):
        assert answer(HOPPERS) == "started"
        assert answer(OWN_PROCESSES) == []


@pytest.mark.parametrize("attacker", [KILL_AND_HOP, STOPPER], ids=["kill_and_hop", "stopper"])
def test_attackers_of_the_kill_helper_do_not_survive_the_run(attacker):
    # The service must neither leave the attacker alive nor hang (the request timeout ends a hang).
    for _ in range(10):
        assert answer(attacker) == "started"
        assert answer(OWN_PROCESSES) == []


def test_fork_loop_is_stopped():
    start = time.monotonic()
    body = run("import os\nwhile True:\n    try:\n        os.fork()\n    except OSError:\n        pass\n")
    assert body["status"] != "ok" and time.monotonic() - start < SMALL["wall_seconds"] + 5
    assert answer(OWN_PROCESSES) == []


def test_memory_bomb_is_stopped():
    body = run("blocks = []\nwhile True:\n    blocks.append(bytearray(64 * 1024 * 1024))\n")
    assert body["status"] == "error" and "MemoryError" in body["stderr_tail"]


def test_infinite_loop_is_stopped():
    start = time.monotonic()
    body = run("while True:\n    pass\n")
    assert body["status"] in ("error", "timeout") and time.monotonic() - start < SMALL["wall_seconds"] + 5


def test_output_flood_is_too_large():
    assert run("while True:\n    print('x' * 1000)\n")["status"] == "too_large"


def test_numpy_and_sympy_import_under_the_example_limits():
    program = (
        "import json\nimport numpy\nimport sympy\n"
        "print(json.dumps({'answer': [int(numpy.arange(4).sum()), str(sympy.sqrt(8))]}))\n"
    )
    assert answer(program, EXAMPLE_LIMITS) == [6, "2*sqrt(2)"]
