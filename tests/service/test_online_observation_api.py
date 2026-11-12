"""Tiny real isolated HTTP evidence; opaque model bytes, no model execution."""

import copy

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.online_observation_api import OnlineObservationRequest
from dsnnml.service.pod_projection_worker import ProjectionEvaluationError
from tests.service.test_online_observation import sources


def body(root):
    model, observations, labels = sources(root)
    return dict(model=model, observations=observations, labels=labels, runtime_hours=10.)


@pytest.mark.parametrize("with_labels", [True, False])
def test_real_http_report_no_jobs_no_source_mutations(tmp_path, with_labels):
    request = body(tmp_path)
    if not with_labels:
        request.pop("labels")
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        result = client.post("/online-observations/evaluate", json=request)
        assert result.status_code == 200, result.text
        report = result.json()["report"]
        assert report["status"] == ("evaluated" if with_labels else "awaiting_labels")
        assert not report["execution_authorized"] and not report["model_format_verified"]
        assert not report["prediction_model_execution_verified"]
        assert client.get("/jobs").json()["jobs"] == []
        schema = client.get("/openapi.json").json()
        for name, definition in schema["components"]["schemas"].items():
            if name.startswith("Online"):
                assert all(field.get("description") for field in definition.get("properties", {}).values()), name
    assert all((tmp_path / name).read_bytes() == raw for name, raw in before.items())


@pytest.mark.parametrize("invalid", [True, "10", -1])
def test_invalid_runtime_never_dispatches_worker(tmp_path, monkeypatch, invalid):
    from dsnnml.service import online_observation_api

    request = body(tmp_path)
    request["runtime_hours"] = invalid
    monkeypatch.setattr(online_observation_api, "observe_isolated", lambda *a: pytest.fail("invalid request dispatched"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert client.post("/online-observations/evaluate", json=request).status_code == 422
        assert client.get("/jobs").json()["jobs"] == []


def test_corrupt_source_is_sanitized_and_creates_no_job(tmp_path):
    request = body(tmp_path)
    (tmp_path / "labels.npz").write_bytes(b"bad")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        result = client.post("/online-observations/evaluate", json=request)
        assert result.status_code == 422
        assert "ONLINE_OBSERVATION_INVALID" in result.text
        assert str(tmp_path) not in result.text
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("code,status", [("BUSY", 503), ("TIMEOUT", 504), ("INVALID", 422)])
def test_error_mapping(tmp_path, monkeypatch, code, status):
    from dsnnml.service import online_observation_api

    def fail(*a):
        raise ProjectionEvaluationError("ONLINE_OBSERVATION_" + code, "internal not exposed")
    monkeypatch.setattr(online_observation_api, "observe_isolated", fail)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/online-observations/evaluate", json=body(tmp_path))
        assert response.status_code == status
        assert "internal not exposed" not in response.text


def test_parent_rejects_wrong_sources_policy_digest_and_authority(tmp_path):
    from dsnnml.service.online_observation import assess_observation_artifacts
    from dsnnml.service.online_observation_worker import verify_report
    from dsnnml.training.online.incremental import IncrementalConfig

    request = OnlineObservationRequest(**body(tmp_path)).model_dump()
    report = assess_observation_artifacts(request["model"], request["observations"], request["labels"],
        runtime_hours=request["runtime_hours"], config=IncrementalConfig(**request["policy"]))
    assert verify_report(request, report) == report
    for field in ("sources", "policy", "assessment_identity_sha256", "execution_authorized", "status", "binding_scope"):
        bad = copy.deepcopy(report)
        bad[field] = True if field == "execution_authorized" else {} if field in ("sources", "policy") else "0" * 64
        with pytest.raises(ValueError):
            verify_report(request, bad)


def test_real_busy_slot_and_injected_timeout_release(tmp_path, monkeypatch):
    import subprocess

    from dsnnml.service import pod_projection_worker as worker

    request = OnlineObservationRequest(**body(tmp_path)).model_dump()
    assert worker._SLOT.acquire(blocking=False)
    try:
        with pytest.raises(ProjectionEvaluationError, match="CPU") as caught:
            worker.observe_isolated(request)
        assert caught.value.code == "ONLINE_OBSERVATION_BUSY"
    finally:
        worker._SLOT.release()
    def timeout(*a, **kw):
        raise subprocess.TimeoutExpired("test", 30)
    monkeypatch.setattr(worker.subprocess, "run", timeout)
    with pytest.raises(ProjectionEvaluationError) as caught:
        worker.observe_isolated(request)
    assert caught.value.code == "ONLINE_OBSERVATION_TIMEOUT"
    assert worker._SLOT.acquire(blocking=False)
    worker._SLOT.release()
