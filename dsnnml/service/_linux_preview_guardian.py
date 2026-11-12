"""Private stdlib-only subreaper for one trusted preview, invoked by file path.

Never import through the package: its initialization may import Torch. This
process alone adopts descendants; the embedding service's wait/signal policy
is untouched. Not a cgroup, resource sandbox, or recovery authorization.
"""

import base64
import ctypes
import hashlib
import json
import os
import select
import signal
import subprocess
import sys
import time
from pathlib import Path

MAX_SPEC_BYTES = 12 * 1024 * 1024
MAX_CHILDREN = 4096
CLEANUP_SECONDS = 2


def _arm():
    libc = ctypes.CDLL(None, use_errno=True)
    # Reset only this fresh supervisor, before any child exists. Ignoring
    # SIGCHLD would permit automatic reaping and invalidate PID ownership.
    signal.signal(signal.SIGCHLD, signal.SIG_DFL)
    if libc.prctl(36, ctypes.c_ulong(1), 0, 0, 0) != 0:  # PR_SET_CHILD_SUBREAPER
        raise OSError(ctypes.get_errno(), "cannot establish preview subreaper")
    value = ctypes.c_int()
    if libc.prctl(37, ctypes.byref(value), 0, 0, 0) != 0 or value.value != 1:
        raise RuntimeError("preview subreaper not confirmed")


def _exitcode(status):
    if os.WIFEXITED(status):
        return os.WEXITSTATUS(status)
    if os.WIFSIGNALED(status):
        return -os.WTERMSIG(status)
    raise RuntimeError("child termination not observed")


def _stop_owned_children(reaped):
    """Single-threaded owner: kill only waitable children, then require ECHILD.

Do not treat an empty /proc listing as proof. Exited children are reaped here
only; between reading children and signaling them a dead child remains a
zombie, so its PID cannot be reused. Killing each live parent adopts any
remaining descendants, even ones which called setsid or double-forked.
"""
    deadline = time.monotonic() + CLEANUP_SECONDS
    child_file = Path(f"/proc/self/task/{os.getpid()}/children")
    while time.monotonic() < deadline:
        while True:
            try:
                pid, status = os.waitpid(-1, os.WNOHANG)
            except ChildProcessError:
                return  # Kernel says there are no owned children left.
            if pid == 0:
                break
            reaped[pid] = _exitcode(status)
            if len(reaped) > MAX_CHILDREN:
                raise RuntimeError("preview descendant limit exceeded")
        with child_file.open("rb") as stream:
            raw = stream.read(65537)
        if len(raw) > 65536:
            raise RuntimeError("preview child listing exceeds bound")
        children = [int(value) for value in raw.split()]
        if len(children) > MAX_CHILDREN:
            raise RuntimeError("preview child count exceeds bound")
        for pid in children:
            if pid <= 0 or pid == os.getpid():
                raise RuntimeError("invalid owned child")
            # WNOWAIT never frees the PID before kill; ECHILD is a refusal,
            # not permission to signal a process obtained from a stale list.
            exited = os.waitid(os.P_PID, pid, os.WEXITED | os.WNOHANG | os.WNOWAIT)
            if exited is None:
                os.kill(pid, signal.SIGKILL)
        time.sleep(.005)
    raise RuntimeError("preview descendant exit unproven")


def main():
    spec_path, report_path = map(Path, sys.argv[1:])
    with spec_path.open("rb") as stream:
        raw = stream.read(MAX_SPEC_BYTES + 1)
    if len(raw) > MAX_SPEC_BYTES:
        raise ValueError("preview specification too large")
    spec = json.loads(raw)
    if not sys.platform.startswith("linux") or os.getppid() != spec["parent_pid"]:
        raise RuntimeError("preview owner unavailable")
    request = base64.b64decode(spec["request"], validate=True)
    if len(request) > 8 * 1024 * 1024:
        raise ValueError("preview request exceeds bound")
    _arm()
    if time.monotonic() >= spec["deadline"]:
        # The owner still needs an explicit stopped observation, even when
        # the absolute deadline expired before any preview worker was born.
        _stop_owned_children({})
        report = dict(nonce=spec["nonce"], request_sha256=hashlib.sha256(request).hexdigest(),
                      timed_out=True, tree=dict(backend="linux_subreaper", supervisor_pid=os.getpid(),
                                               child_pid=None, exitcode=None, active_processes=0, reaped_processes=0))
        with report_path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, allow_nan=False)
        return 0
    # A fresh private supervisor has no other children. Never adopt in the
    # caller or inspect arbitrary host PIDs.
    reaped = {}
    worker = None
    halted = []
    signal.signal(signal.SIGTERM, lambda *_: halted.append(True))
    signal.signal(signal.SIGINT, lambda *_: halted.append(True))
    reason = "completed"
    cleanup_attempted = False
    try:
        if os.getppid() != spec["parent_pid"]:
            raise RuntimeError("preview owner changed before spawn")
        worker = subprocess.Popen(spec["command"], stdin=subprocess.PIPE,
                                  stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                  close_fds=True)
        os.set_blocking(worker.stdin.fileno(), False)
        sent = 0
        while True:
            if time.monotonic() >= spec["deadline"]:
                reason = "deadline"
                break
            if halted:
                reason = "signal"
                break
            if os.waitid(os.P_PID, worker.pid, os.WEXITED | os.WNOHANG | os.WNOWAIT) is not None:
                if sent != len(request):
                    raise RuntimeError("preview exited before request delivery")
                break
            write_fds = [worker.stdin.fileno()] if not worker.stdin.closed else []
            readable, writable, _ = select.select([sys.stdin.fileno()], write_fds, [], .01)
            if readable:
                # Lifeline carries no data. EOF is owner loss/cancellation;
                # unrelated worker descendants never inherit this descriptor.
                os.read(sys.stdin.fileno(), 1)
                reason = "owner_lost"
                break
            if writable:
                try:
                    sent += os.write(worker.stdin.fileno(), request[sent:sent + 8192])
                except BlockingIOError:
                    continue
                if sent == len(request):
                    worker.stdin.close()
        cleanup_attempted = True
        _stop_owned_children(reaped)
        if worker.pid not in reaped:
            raise RuntimeError("preview root exit absent")
        worker.returncode = reaped[worker.pid]
        if reason in {"owner_lost", "signal"}:
            return 2  # No approval record when ownership/communication was lost.
        report = dict(nonce=spec["nonce"], request_sha256=hashlib.sha256(request).hexdigest(),
                      timed_out=reason == "deadline", tree=dict(
                          backend="linux_subreaper", supervisor_pid=os.getpid(), child_pid=worker.pid,
                          exitcode=worker.returncode, active_processes=0, reaped_processes=len(reaped)))
        with report_path.open("x", encoding="utf-8") as stream:
            json.dump(report, stream, allow_nan=False)
        return 0
    finally:
        if worker is not None:
            try:
                if not cleanup_attempted:
                    _stop_owned_children(reaped)
            finally:
                if worker.pid in reaped:
                    worker.returncode = reaped[worker.pid]
                if not worker.stdin.closed:
                    worker.stdin.close()


if __name__ == "__main__":
    sys.exit(main())
