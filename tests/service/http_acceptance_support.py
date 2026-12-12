"""Bounded HTTP completion observer without a test-runner dependency."""

import time


def wait_for_job(client, job_id: str, timeout: float = 90) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/jobs/{job_id}")
        assert response.status_code == 200, response.text
        info = response.json()
        if info["status"] in {"succeeded", "failed", "canceled"}:
            return info
        time.sleep(0.05)
    raise TimeoutError(job_id)
