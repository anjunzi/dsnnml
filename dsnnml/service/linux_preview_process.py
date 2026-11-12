"""Linux-only trusted preview adapter; no change to SDK host process policy.

The private guardian observes its own descendants, not arbitrary host PIDs.
Missing proof always refuses. Do not reuse this transient observation for
training/retry admission or claim survival of the guardian's own SIGKILL.
"""

import base64
import hashlib
import json
import math
import os
import subprocess
import sys
import tempfile
import time
import uuid
from pathlib import Path


def run_linux_preview(command, *, request, timeout):
    if not sys.platform.startswith("linux"):
        raise ValueError("Linux preview supervision required")
    if type(timeout) not in (int, float) or not math.isfinite(timeout) or not 0 < timeout <= 45:
        raise ValueError("preview timeout must be within 45 seconds")
    if not isinstance(request, bytes) or len(request) > 8 * 1024 * 1024:
        raise ValueError("preview request exceeds bounds")
    if not isinstance(command, list) or not command or any(not isinstance(v, str) or not v for v in command):
        raise ValueError("trusted preview command required")
    started = time.monotonic()
    nonce = uuid.uuid4().hex
    with tempfile.TemporaryDirectory(prefix="dsnnml-linux-preview-") as directory:
        spec_path, report_path = Path(directory) / "request.json", Path(directory) / "proof.json"
        spec_path.write_text(json.dumps(dict(command=command, request=base64.b64encode(request).decode("ascii"),
                                            deadline=started + timeout, parent_pid=os.getpid(), nonce=nonce)),
                             encoding="utf-8")
        guardian = Path(__file__).with_name("_linux_preview_guardian.py")
        # -I/-S and direct file invocation avoid package/Torch initialization in
        # the process which owns children and reaps them. Worker imports stay
        # unchanged; the service's env, signals and subreaper status stay intact.
        process = subprocess.Popen([sys.executable, "-I", "-S", "-B", str(guardian), str(spec_path), str(report_path)],
                                   stdin=subprocess.PIPE, stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL,
                                   close_fds=True)
        try:
            while process.poll() is None and time.monotonic() < started + timeout + 2.5:
                time.sleep(.01)
            if process.poll() is None:
                raise RuntimeError("Linux preview guardian exit unproven")
            if process.returncode != 0:
                raise RuntimeError("Linux preview ownership unavailable")
            with report_path.open("rb") as stream:
                raw = stream.read(4097)
            if len(raw) > 4096:
                raise RuntimeError("Linux preview proof exceeds bound")
            report = json.loads(raw)
            if (set(report) != {"nonce", "request_sha256", "timed_out", "tree"}
                    or report["nonce"] != nonce
                    or report["request_sha256"] != hashlib.sha256(request).hexdigest()
                    or type(report["timed_out"]) is not bool):
                raise RuntimeError("Linux preview proof binding invalid")
            tree = report["tree"]
            if (not isinstance(tree, dict) or set(tree) != {"backend", "supervisor_pid", "child_pid",
                                                          "exitcode", "active_processes", "reaped_processes"}
                    or tree["backend"] != "linux_subreaper" or tree["supervisor_pid"] != process.pid
                    or type(tree["supervisor_pid"]) is not int
                    or type(tree["active_processes"]) is not int or tree["active_processes"] != 0
                    or type(tree["reaped_processes"]) is not int):
                raise RuntimeError("Linux preview descendant stop unproven")
            if tree["child_pid"] is None:
                if not report["timed_out"] or tree["exitcode"] is not None or tree["reaped_processes"] != 0:
                    raise RuntimeError("Linux preview non-started proof invalid")
            elif (type(tree["child_pid"]) is not int or tree["child_pid"] <= 0
                  or tree["child_pid"] in {process.pid, os.getpid()} or type(tree["exitcode"]) is not int
                  or not 1 <= tree["reaped_processes"] <= 4096):
                raise RuntimeError("Linux preview started proof invalid")
            return dict(tree=tree, timed_out=report["timed_out"], elapsed_seconds=time.monotonic() - started)
        finally:
            # EOF asks a living guardian to clean its own children. Killing the
            # guardian is last-resort cleanup, NEVER proof of descendant exit.
            process.stdin.close()
            if process.poll() is None:
                try:
                    process.wait(timeout=max(0, min(2.25, started + timeout + 2.75 - time.monotonic())))
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait(timeout=.25)
