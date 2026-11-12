"""Owned Windows preview process lifecycle; no budget mutation or training.

The trusted child must block on stdin before doing preview work. Input is sent
only after kill-on-close containment is established. Evidence is in-memory;
callers must persist it before using it for restart reconciliation.
"""

import os
import subprocess
import threading
import time

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service.process_tree import (
    close_windows_job,
    create_windows_job,
    observe_owned_windows_job_exit,
    terminate_windows_job_object,
)


class PreviewOwnershipUnknown(RuntimeError):
    """No proved empty owned tree; a budget owner must remain fenced."""


class _ProcessObservation:
    def __init__(self, process):
        self.process = process

    @property
    def pid(self):
        return self.process.pid

    @property
    def exitcode(self):
        return self.process.poll()

    def is_alive(self):
        return self.process.poll() is None


def run_owned_preview(command, *, request, timeout, cancellation_token=None):
    """Return actual exit/tree evidence, including bounded timeout termination.

No PID-based rediscovery or taskkill fallback can manufacture an owned-tree
proof. BaseException cleans up the handle but deliberately returns no evidence.
"""
    if os.name != "nt":
        raise ValueError("owned preview supervision requires Windows")
    if type(timeout) not in (int, float) or not 0 < timeout <= 45:
        raise ValueError("preview timeout must be within 45 seconds")
    if not isinstance(request, bytes) or len(request) > 8 * 1024 * 1024:
        raise ValueError("preview request exceeds bounds")
    if cancellation_token is not None:
        if not isinstance(cancellation_token, CancellationToken):
            raise ValueError("preview cancellation requires CancellationToken")
        cancellation_token.raise_if_requested("preview_before_spawn")
    started = time.monotonic()
    process, handle = None, None
    io_thread = None
    timed_out, canceled = False, False
    try:
        process = subprocess.Popen(command, stdin=subprocess.PIPE, stdout=subprocess.DEVNULL,
                                   stderr=subprocess.DEVNULL, creationflags=subprocess.CREATE_NO_WINDOW)
        handle, error = create_windows_job(process)
        if handle is None:
            raise PreviewOwnershipUnknown("preview containment unavailable: " + error)
        # Windows communicate() can block writing stdin before it starts its
        # timed wait. Keep ALL pipe IO off the supervisor thread so even a
        # child that never reads the bounded request remains terminable.
        completed = threading.Event()
        failures = []
        def communicate():
            try:
                process.communicate(input=request)
            except BaseException as error:
                failures.append(error)
            finally:
                completed.set()
        io_thread = threading.Thread(target=communicate, name="dsnnml-preview-io", daemon=True)
        io_thread.start()
        while True:
            canceled = cancellation_token is not None and cancellation_token.is_requested
            remaining = timeout - (time.monotonic() - started)
            timed_out = remaining <= 0
            if canceled or timed_out or completed.is_set():
                break
            completed.wait(min(remaining, .05) if cancellation_token is not None else remaining)
        if canceled or timed_out:
            stopped, error = terminate_windows_job_object(handle)
            if not stopped:
                raise PreviewOwnershipUnknown("preview tree termination failed: " + error)
        io_thread.join(timeout=2)
        if io_thread.is_alive():
            raise PreviewOwnershipUnknown("preview communication did not stop")
        if failures:
            raise failures[0]
        observation = _ProcessObservation(process)
        proof = observe_owned_windows_job_exit(observation, handle, allow_success=True)
        if proof is None:
            # A completed parent may leave descendants. Terminate the owned job,
            # then observe again; closing the handle alone is not exit evidence.
            stopped, error = terminate_windows_job_object(handle)
            deadline = time.monotonic() + 2
            while stopped and proof is None and time.monotonic() < deadline:
                time.sleep(0.01)
                proof = observe_owned_windows_job_exit(observation, handle, allow_success=True)
            if proof is None:
                raise PreviewOwnershipUnknown("preview owned tree exit unproven: " + error)
        result = dict(tree=proof, timed_out=timed_out, elapsed_seconds=time.monotonic() - started)
        if cancellation_token is not None:
            # Preserve the exact legacy receipt shape when cancellation was
            # not requested by the caller. A canceled receipt is not success.
            result["canceled"] = canceled or cancellation_token.is_requested
        return result
    finally:
        try:
            if handle is not None:
                close_windows_job(handle)
        finally:
            if process is not None:
                # Handle-close failure must not skip direct-child cleanup.
                # Cleanup alone never authorizes a stopped-tree receipt.
                try:
                    if process.poll() is None:
                        process.kill()
                    process.wait(timeout=2)
                finally:
                    if io_thread is not None:
                        io_thread.join(timeout=2)
                        if io_thread.is_alive():
                            # Closing a buffered pipe owned by a stuck writer
                            # can itself block on its lock; do not hang cleanup.
                            raise PreviewOwnershipUnknown("preview IO cleanup unproven")
                    if process.stdin is not None:
                        process.stdin.close()
