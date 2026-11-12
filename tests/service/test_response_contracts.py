"""Public success media declarations must not turn JSON errors into downloads."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app


@pytest.mark.parametrize("suffix,media,format_", [
    ("model", "application/octet-stream", "binary"),
    ("bundle", "application/zip", "binary"),
    ("fmu", "application/zip", "binary"),
    ("logs", "text/event-stream", None),
])
def test_download_and_event_stream_success_schema_preserves_json_errors(tmp_path, suffix, media, format_):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        spec = client.get("/openapi.json").json()
        responses = spec["paths"]["/jobs/{job_id}/" + suffix]["get"]["responses"]
        content = responses["200"]["content"]
        assert set(content) == {media}
        assert content[media]["schema"]["type"] == "string"
        assert content[media]["schema"].get("format") == format_
        assert "application/json" in responses["404"]["content"]
        missing = client.get("/jobs/nonexistent/" + suffix)
        assert missing.status_code == 404
        assert missing.headers["content-type"].startswith("application/json")
        assert missing.json()["error"]["code"] == "JOB_NOT_FOUND"
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("suffix", ["model", "bundle", "fmu"])
def test_failed_run_download_is_json_and_does_not_retry_or_mutate_source(tmp_path, suffix):
    from tests.service.test_service import _production_request, _wait_terminal

    calls = []

    def fail(context):
        calls.append(context.job_id)
        raise RuntimeError("synthetic failure without training")

    root = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=root, runner=fail)) as client:
        submitted = client.post("/production-orders", json=_production_request())
        assert submitted.status_code == 202, submitted.text
        job_id = submitted.json()["job_id"]
        assert _wait_terminal(client, job_id)["status"] == "failed"
        # The completed synthetic runner has no training or export artifacts.
        before = {p.relative_to(root / job_id): p.read_bytes()
                  for p in (root / job_id).rglob("*") if p.is_file()}
        jobs = client.get("/jobs").json()
        orders = client.get("/production-orders").json()
        for _ in range(2):
            response = client.get(f"/jobs/{job_id}/{suffix}")
            assert response.status_code == 409
            assert response.headers["content-type"].startswith("application/json")
            assert "content-disposition" not in response.headers
            assert set(response.json()) == {"error"}
            error = response.json()["error"]
            assert error["code"] == "JOB_ARTIFACTS_UNAVAILABLE"
            assert error["location"]["field"] == "job_id"
            assert error["retryable"] is False
        assert calls == [job_id]
        assert client.get("/jobs").json() == jobs
        assert client.get("/production-orders").json() == orders
        assert before == {p.relative_to(root / job_id): p.read_bytes()
                          for p in (root / job_id).rglob("*") if p.is_file()}
