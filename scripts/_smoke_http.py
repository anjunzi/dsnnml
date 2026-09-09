"""Owned loopback HTTP transport shared by production-chain smoke scripts."""

from __future__ import annotations

import math
import multiprocessing
import os
import socket
import threading
import time
from contextlib import contextmanager
from pathlib import Path

import httpx
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.process_tree import (
    close_windows_job,
    create_windows_job,
    isolate_current_process_group,
    terminate_process_tree,
)


def _serve_http(listener, jobs_dir, timeout, start_event, stop_event, max_workers=1) -> None:
    """Spawn-safe server entry point; every worker belongs to this smoke only."""
    import uvicorn

    isolate_current_process_group()
    start_event.wait()
    app = create_app(
        jobs_dir=jobs_dir, max_workers=max_workers, execution_mode="process",
        cancel_grace_seconds=2.0, run_timeout_seconds=timeout,
    )
    server = uvicorn.Server(uvicorn.Config(
        app, host="127.0.0.1", port=listener.getsockname()[1],
        log_level="error", access_log=False, lifespan="on", timeout_graceful_shutdown=5,
    ))

    def stop_when_requested():
        stop_event.wait()
        server.should_exit = True

    threading.Thread(target=stop_when_requested, daemon=True).start()
    server.run(sockets=[listener])


@contextmanager
def smoke_client(jobs_dir: Path, timeout: float, transport: str, *, max_workers: int = 1, resources=None):
    if type(max_workers) is not int or max_workers not in (1, 2):
        raise ValueError("smoke max_workers must be 1 or 2")
    if transport not in {"in-process", "http"}:
        raise ValueError("transport must be in-process or http")
    if not math.isfinite(timeout) or timeout <= 0:
        raise ValueError("timeout must be a finite positive number")
    if transport == "in-process":
        with TestClient(create_app(jobs_dir=jobs_dir, max_workers=max_workers)) as client:
            yield client, {"transport": transport}
        return

    context = multiprocessing.get_context("spawn")
    start_event, stop_event = context.Event(), context.Event()
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as listener:
        # Keep this socket reserved until the child is stopped. Closing a probe
        # socket before starting uvicorn would allow another process to take it.
        if os.name == "nt":
            listener.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        listener.bind(("127.0.0.1", 0))
        listener.listen(128)
        service_url = f"http://127.0.0.1:{listener.getsockname()[1]}"
        process = context.Process(
            target=_serve_http, name="dsnnml-smoke-http",
            args=(listener, str(jobs_dir), timeout, start_event, stop_event, max_workers),
        )
        windows_job = None
        containment_error = ""
        try:
            process.start()
            windows_job, containment_error = create_windows_job(process)
            if containment_error:
                raise RuntimeError(f"cannot contain smoke server: {containment_error}")
            if resources is not None:
                resources.bind(windows_job if os.name == "nt" else process.pid)
            start_event.set()
            with httpx.Client(
                base_url=service_url, trust_env=False,
                timeout=httpx.Timeout(min(10.0, max(1.0, timeout))),
            ) as client:
                ready_deadline = time.monotonic() + min(timeout, 30.0)
                while True:
                    if not process.is_alive():
                        raise RuntimeError(f"smoke HTTP server exited: {process.exitcode}")
                    try:
                        ready = client.get("/health", timeout=0.5)
                        ready.raise_for_status()
                        break
                    except httpx.TransportError:
                        if time.monotonic() >= ready_deadline:
                            raise TimeoutError("smoke HTTP server did not become ready")
                        time.sleep(0.05)
                yield client, {
                    "transport": "http", "service_url": service_url,
                    "service_pid": process.pid,
                }
        finally:
            stop_event.set()
            try:
                if process.pid is not None:
                    # The lifespan first cancels any remaining owned Run.
                    # Never terminate an unrelated process by name or port.
                    process.join(timeout=10.0)
                    if process.is_alive():
                        terminate_process_tree(
                            process, reason="smoke_shutdown_timeout",
                            windows_job_handle=windows_job,
                            containment_error=containment_error,
                        )
            finally:
                if resources is not None:
                    resources.finish()
                if windows_job is not None:
                    close_windows_job(windows_job)
            if process.pid is not None and process.is_alive():
                process.join(timeout=2.0)
                if process.is_alive():
                    raise RuntimeError("smoke server failed to stop")
            process.close()
