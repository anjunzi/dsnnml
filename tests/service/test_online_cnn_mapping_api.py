"""Numeric-worker error translation and shared-slot cleanup; no training."""

import subprocess

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.pod_projection_worker import ProjectionEvaluationError
from tests.service.test_online_cnn_mapping import mapping_body


@pytest.mark.parametrize("code,status", [("BUSY", 503), ("TIMEOUT", 504), ("INVALID", 422)])
def test_numeric_error_http_status_is_not_flattened(tmp_path, monkeypatch, code, status):
    from dsnnml.service import online_candidate_review as module

    request = mapping_body(tmp_path)
    body = {"observation": {**request["observation"], "runtime_hours": 1}, "cnn_inputs": request["inputs"],
        "candidate": {**request["candidate"], "reason": "fixture"}, "observation_namespace": "synthetic-fixture"}
    body["candidate"]["assessment"]["retention_data"] = body["candidate"]["assessment"]["adaptation_data"]
    def fail(*args):
        raise ProjectionEvaluationError("ONLINE_CNN_MAPPING_" + code, "private worker detail")
    monkeypatch.setattr(module, "review_candidate", fail)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/online-observations/parents/unused/candidate-review", json=body)
        assert response.status_code == status, response.text
        assert "private worker" not in response.text
        assert client.get("/jobs").json()["jobs"] == []


def test_real_slot_busy_and_injected_timeout_release(tmp_path, monkeypatch):
    from dsnnml.service import pod_projection_worker as module

    body = mapping_body(tmp_path)
    assert module._SLOT.acquire(blocking=False)
    try:
        with pytest.raises(ProjectionEvaluationError) as error:
            module.map_cnn_isolated(body)
        assert error.value.code == "ONLINE_CNN_MAPPING_BUSY"
    finally:
        module._SLOT.release()
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("fixture", 30)
    monkeypatch.setattr(module.subprocess, "run", timeout)
    with pytest.raises(ProjectionEvaluationError) as error:
        module.map_cnn_isolated(body)
    assert error.value.code == "ONLINE_CNN_MAPPING_TIMEOUT"
    assert module._SLOT.acquire(blocking=False)
    module._SLOT.release()
