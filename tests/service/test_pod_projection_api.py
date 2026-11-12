"""HTTP + real CPU subprocess evaluation, no fitting or production jobs."""

import subprocess

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import pod_projection_worker as worker
from dsnnml.service.app import create_app
from tests.service.test_pod_projection_execution import inputs


def test_real_http_evaluation_and_openapi(tmp_path):
    projection, trajectory = inputs(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        result = client.post("/pod-projections/evaluate", json={"projection": projection, "trajectory": trajectory})
        assert result.status_code == 200, result.text
        report = result.json()
        assert report["metrics"]["state_error"]["rmse_per_coordinate"][1] > 1
        assert report["metrics"]["output_error"]["max_abs_per_coordinate"][0] < 1e-12
        assert report["projection"]["checksum"] == projection["checksum"]
        assert client.get("/jobs").json()["jobs"] == []
        schema = client.get("/openapi.json").json()
        for name in ("ProjectionArtifactRef", "ProjectionTrajectoryRef", "ProjectionEvaluationRequest",
                     "ProjectionEvaluationResponse", "ProjectionBuildInput", "ProjectionBuildRequest", "ProjectionRegistration"):
            assert all(item.get("description") for item in schema["components"]["schemas"][name]["properties"].values())
        assert "504" in schema["paths"]["/pod-projections/evaluate"]["post"]["responses"]
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}


def test_real_worker_rejects_changed_bytes_without_path_leak(tmp_path):
    projection, trajectory = inputs(tmp_path)
    (tmp_path / "trajectory.npz").write_bytes(b"changed")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        result = client.post("/pod-projections/evaluate", json={"projection": projection, "trajectory": trajectory})
        assert result.status_code == 422
        assert result.json()["error"]["code"] == "POD_EVALUATION_INVALID"
        assert str(tmp_path) not in result.text
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("failure", ["busy", "timeout", "crash"])
def test_isolation_failures_release_slot(tmp_path, monkeypatch, failure):
    projection, trajectory = inputs(tmp_path)
    if failure == "busy":
        assert worker._SLOT.acquire(blocking=False)
    else:
        def fail(*args, **kwargs):
            if failure == "timeout":
                raise subprocess.TimeoutExpired("test", kwargs["timeout"])
            return subprocess.CompletedProcess(args[0], 1)
        monkeypatch.setattr(worker.subprocess, "run", fail)
    try:
        with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
            result = client.post("/pod-projections/evaluate", json={"projection": projection, "trajectory": trajectory})
            assert result.status_code == {"busy": 503, "timeout": 504, "crash": 422}[failure]
            assert client.get("/jobs").json()["jobs"] == []
    finally:
        if failure == "busy":
            worker._SLOT.release()
    assert worker._SLOT.acquire(blocking=False)
    worker._SLOT.release()
