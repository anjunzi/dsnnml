import copy
import subprocess

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import online_drift_api as api
from dsnnml.service import pod_projection_worker as worker
from dsnnml.service.app import create_app
from dsnnml.service.online_drift import _digest, assess_drift_artifacts
from dsnnml.service.online_drift_worker import verify_report
from tests.service.test_online_drift import sources


def body(root):
    reference, current = sources(root)
    return dict(reference=reference, current=current, thresholds=[.5], minimum_samples=2)


@pytest.mark.parametrize("minimum,status", [(2, "threshold_exceeded"), (3, "insufficient_samples")])
def test_real_isolated_http_zero_jobs(tmp_path, minimum, status):
    request = body(tmp_path)
    request["minimum_samples"] = minimum
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        result = client.post("/online-drift/evaluate", json=request)
        assert result.status_code == 200, result.text
        assert result.json()["report"] == assess_drift_artifacts(**request)
        assert result.json()["report"]["status"] == status
        assert client.get("/jobs").json()["jobs"] == []
        schema = client.get("/openapi.json").json()
        for name, definition in schema["components"]["schemas"].items():
            if name.startswith("Drift"):
                assert all(f.get("description") for f in definition.get("properties", {}).values())
    assert all((tmp_path / name).read_bytes() == raw for name, raw in before.items())


@pytest.mark.parametrize("bad", [[True], [".5"], [-1], [2], [10**100], []])
def test_invalid_threshold_never_dispatches(tmp_path, monkeypatch, bad):
    request = body(tmp_path)
    request["thresholds"] = bad
    monkeypatch.setattr(api, "drift_isolated", lambda *a: pytest.fail("invalid dispatched"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert client.post("/online-drift/evaluate", json=request).status_code == 422


def test_corrupt_source_sanitized(tmp_path):
    request = body(tmp_path)
    (tmp_path / "current.npz").write_bytes(b"bad")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        result = client.post("/online-drift/evaluate", json=request)
        assert result.status_code == 422
        assert "ONLINE_DRIFT_INVALID" in result.text and str(tmp_path) not in result.text
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("field,value", [
    ("execution_authorized", True), ("minimum_samples", True), ("sources", {}),
    ("coordinates", []), ("status", "within_thresholds"), ("reference_sample_count", 4),
    ("metrics", {"maximum_distance": .1, "per_feature": []}),
    ("statistical_significance_status", "significant"),
])
def test_parent_rejects_self_consistent_digest_with_wrong_contract(tmp_path, field, value):
    request = body(tmp_path)
    result = assess_drift_artifacts(**request)
    assert verify_report(request, result) == result
    result[field] = copy.deepcopy(value)
    result.pop("assessment_identity_sha256")
    result["assessment_identity_sha256"] = _digest(result)
    with pytest.raises(ValueError):
        verify_report(request, result)


def test_real_slot_busy_and_injected_timeout_release(tmp_path, monkeypatch):
    request = body(tmp_path)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert worker._SLOT.acquire(blocking=False)
        try:
            result = client.post("/online-drift/evaluate", json=request)
            assert result.status_code == 503
        finally:
            worker._SLOT.release()
        def timeout(*a, **kw):
            raise subprocess.TimeoutExpired("injected", 30)
        monkeypatch.setattr(worker.subprocess, "run", timeout)
        result = client.post("/online-drift/evaluate", json=request)
        assert result.status_code == 504
        assert worker._SLOT.acquire(blocking=False)
        worker._SLOT.release()
