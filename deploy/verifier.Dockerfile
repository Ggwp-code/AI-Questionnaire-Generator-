# Verifier service: runs untrusted verifier programs. Build from the repository root:
#   docker build -f deploy/verifier.Dockerfile -t tribunal-verifier .
# Run with networking off, a read-only root, a size-capped /tmp, a memory cap (the bound on all of a
# run's memory, System V shared memory included) and a restart policy (the service exits when it
# cannot clean up after a run); VERIFIER_TOKEN is required:
#   docker run --network none --read-only --memory 2g --tmpfs /tmp:rw,size=64m,mode=1777 \
#     --restart on-failure -e VERIFIER_TOKEN tribunal-verifier
FROM python:3.12-slim

# tini (PID 1) reaps killed programs, whose zombies would otherwise count against RLIMIT_NPROC.
# The sandbox uid is fixed and unusual because RLIMIT_NPROC counts every process of a uid on the
# kernel, the host's included. uid 10002 stays unused: it is the real uid of the service's kill
# helper (service.py). Both are reserved: no other image may use 10001 or 10002. No setuid or setgid programs are left for a program to exec.
# No directory but /tmp stays world-writable (the base image also ships /var/tmp and /run/lock that way): where
# the root is writable (Cloudflare, or a run without --read-only), files left there would outlive the run.
# service.py refuses to start if the sandbox user can still write anywhere outside /tmp, /dev/shm and /dev/mqueue.
RUN apt-get update \
 && apt-get install -y --no-install-recommends tini \
 && rm -rf /var/lib/apt/lists/* \
 && pip install --no-cache-dir numpy==2.5.5 sympy==1.14.0 mpmath==1.3.0 \
 && useradd --uid 10001 --user-group --no-create-home --home-dir /nonexistent --shell /usr/sbin/nologin sandbox \
 && find / -xdev -perm /6000 -type f -exec chmod a-s {} + \
 && find / -xdev -type d -perm -0002 ! -path /tmp -exec chmod o-w {} +

COPY backend/src/tribunal/verifier/runner.py backend/src/tribunal/verifier/service.py /app/tribunal/verifier/
ENV PYTHONPATH=/app PYTHONDONTWRITEBYTECODE=1
EXPOSE 8080
# No USER: the service stays root only to switch each program to the sandbox user (see service.py).
ENTRYPOINT ["/usr/bin/tini", "--"]
CMD ["python", "-m", "tribunal.verifier.service"]
