"""Owned loopback process for explicit S3 HTTP acceptance, never deployment."""

import os
import socket
import subprocess
import sys
import time
from contextlib import contextmanager

import httpx


@contextmanager
def checked_log(log_path, credentials):
    """Retain an exclusive owned log and inspect it on every exit path."""
    log = log_path.open("xb")
    try:
        with log:
            yield log
    finally:
        content = log_path.read_bytes()
        if any(value.encode() in content for value in credentials.values() if value):
            raise AssertionError("owned acceptance log contains credential material") from None


@contextmanager
def socket_api(config_path, digest, jobs, log_path, *, credentials, source_job_id):
    """Start the real serve CLI; refuse a missing source before making writes."""
    environment = {**os.environ, "DSNNML_S3_ACCESS_KEY": credentials["access_key"],
                   "DSNNML_S3_SECRET_KEY": credentials["secret_key"]}
    environment.pop("DSNNML_S3_SESSION_TOKEN", None)
    if credentials.get("session_token"):
        environment["DSNNML_S3_SESSION_TOKEN"] = credentials["session_token"]
    with socket.socket() as reservation:
        reservation.bind(("127.0.0.1", 0))
        port = reservation.getsockname()[1]
    command = [sys.executable, "-B", "-m", "scripts.serve", "--host", "127.0.0.1",
               "--port", str(port), "--jobs-dir", str(jobs.resolve()),
               "--s3-config", str(config_path.resolve()), "--s3-config-sha256", digest]
    with checked_log(log_path, credentials) as log:
        process = subprocess.Popen(command, env=environment, stdout=log, stderr=subprocess.STDOUT)
        try:
            with httpx.Client(base_url=f"http://127.0.0.1:{port}", trust_env=False, timeout=5) as api:
                deadline = time.monotonic() + 30
                while True:
                    if process.poll() is not None:
                        raise AssertionError("owned S3 serve process exited before readiness")
                    try:
                        ready = api.get(f"/jobs/{source_job_id}")
                        if ready.status_code == 200:
                            assert ready.json()["job_id"] == source_job_id
                            break
                    except httpx.TransportError:
                        pass
                    if time.monotonic() >= deadline:
                        raise AssertionError("owned S3 serve process did not become ready")
                    time.sleep(.1)
                assert process.poll() is None
                yield api
                statuses = api.get("/jobs")
                assert statuses.status_code == 200
                assert all(job["status"] in ("succeeded", "failed", "canceled")
                           for job in statuses.json()["jobs"]), "acceptance left active jobs"
                assert process.poll() is None
        finally:
            # Kill only our own server; never PID-match other services.
            if process.poll() is None:
                process.terminate()
            try:
                process.wait(timeout=15)
            except subprocess.TimeoutExpired:
                process.kill()
                process.wait(timeout=5)
