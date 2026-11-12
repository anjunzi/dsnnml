import copy
import json

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.compute_device import ComputeDeviceError
from tests.service.test_service import _production_request, _wait_terminal


@pytest.fixture
def failed_client(tmp_path):
    def fail(ctx):
        raise RuntimeError("simulated worker failure")

    app = create_app(jobs_dir=tmp_path / "jobs", runner=fail)
    with TestClient(app) as client:
        source = client.post("/production-orders", json=_production_request()).json()["job_id"]
        assert _wait_terminal(client, source)["status"] == "failed"
        yield client, app.state.manager, source


def test_preview_creates_nothing_and_does_not_consume_key(failed_client, monkeypatch):
    client, manager, source = failed_client
    before = client.get("/jobs").json()
    orders = client.get("/production-orders").json()
    request = {"idempotency_key": "preview-key", "reason": "retry"}
    with monkeypatch.context() as patch:
        def forbidden(*args, **kwargs):
            pytest.fail("preview must not enqueue a run")
        patch.setattr(manager, "_enqueue_run", forbidden)
        for _ in range(2):
            response = client.post(f"/jobs/{source}/retry/validate", json=request)
            assert response.status_code == 200
            report = response.json()
            assert report["eligible"] and not report["idempotent_replay"]
            assert report["existing_job_id"] is None
            assert report["resolved_device"] == "cpu"
            assert report["check_scope"] == "retry_admission"
            assert report["checkpoint_eligibility"] == "not_evaluated"
            assert "checkpoint_integrity" in report["pending_checks"]
    assert client.get("/jobs").json() == before
    assert client.get("/production-orders").json() == orders
    submitted = client.post(f"/jobs/{source}/retry", json=request)
    assert submitted.status_code == 202
    assert not submitted.json()["idempotent_replay"]
    assert submitted.json()["source_job_id"] == source


@pytest.mark.parametrize("status", ["pending", "running", "canceling", "canceled", "succeeded"])
def test_non_failed_state_matches_retry_admission(failed_client, monkeypatch, status):
    client, manager, source = failed_client
    original = manager.get
    info = {**original(source), "status": status}
    monkeypatch.setattr(manager, "get", lambda job: info if job == source else original(job))
    preview = client.post(f"/jobs/{source}/retry/validate", json={}).json()
    actual = client.post(f"/jobs/{source}/retry", json={})
    assert not preview["eligible"]
    assert preview["issues"][0]["code"] == actual.json()["error"]["code"] == "JOB_NOT_RETRYABLE"
    assert actual.status_code == 409


def test_missing_order_does_not_fall_back_to_local_json(failed_client, monkeypatch):
    client, manager, source = failed_client
    assert manager.order_path(source).is_file()
    monkeypatch.setattr(manager._orders, "get", lambda order_id: None)
    preview = client.post(f"/jobs/{source}/retry/validate", json={}).json()
    actual = client.post(f"/jobs/{source}/retry", json={})
    assert not preview["eligible"]
    assert preview["issues"][0]["code"] == actual.json()["error"]["code"] == "RETRY_SNAPSHOT_UNAVAILABLE"


def test_invalid_graph_fails_preview_without_side_effects(failed_client, monkeypatch):
    client, manager, source = failed_client
    original = manager._orders.get
    def invalid(order_id):
        record = copy.deepcopy(original(order_id))
        record["order"]["recipe_snapshot"] = {}
        return record
    monkeypatch.setattr(manager._orders, "get", invalid)
    count = len(client.get("/jobs").json()["jobs"])
    report = client.post(f"/jobs/{source}/retry/validate", json={}).json()
    assert not report["eligible"]
    assert report["issues"][0]["code"] == "RETRY_CONFIGURATION_INVALID"
    assert len(client.get("/jobs").json()["jobs"]) == count


def test_replay_and_conflict_use_original_request_semantics(failed_client, monkeypatch):
    client, manager, source = failed_client
    request = {"idempotency_key": "same-key", "reason": "same-reason"}
    child = client.post(f"/jobs/{source}/retry", json=request).json()["job_id"]
    _wait_terminal(client, child)
    def unavailable(device):
        raise ComputeDeviceError("COMPUTE_DEVICE_UNAVAILABLE", "private driver path", requested=device)
    monkeypatch.setattr(manager._compute_devices, "resolve", unavailable)
    preview = client.post(f"/jobs/{source}/retry/validate", json=request).json()
    assert preview["eligible"] and preview["idempotent_replay"]
    assert preview["existing_job_id"] == child
    assert preview["checked"] == ["failed_source", "idempotency"]
    actual = client.post(f"/jobs/{source}/retry", json=request).json()
    assert actual["idempotent_replay"] and actual["job_id"] == child
    conflict = {**request, "reason": "changed"}
    report = client.post(f"/jobs/{source}/retry/validate", json=conflict).json()
    assert not report["eligible"] and report["issues"][0]["code"] == "JOB_RETRY_CONFLICT"
    fresh = client.post(f"/jobs/{source}/retry/validate", json={}).json()
    assert not fresh["eligible"] and fresh["issues"][0]["code"] == "COMPUTE_DEVICE_UNAVAILABLE"
    assert "private" not in str(fresh)


def test_unknown_job_and_schema(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path)) as client:
        assert client.post("/jobs/unknown/retry/validate", json={}).status_code == 404
        schema = client.get("/openapi.json").json()
        operation = schema["paths"]["/jobs/{job_id}/retry/validate"]["post"]
        assert operation["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith("/JobRetryRequest")


def test_extra_fields_are_rejected_without_dispatch(failed_client, monkeypatch):
    client, manager, source = failed_client
    original = manager.retry
    calls = []

    def observed(job_id, **kwargs):
        calls.append((job_id, kwargs))
        return original(job_id, **kwargs)

    monkeypatch.setattr(manager, "retry", observed)
    before = manager.order_path(source).read_bytes()
    jobs = client.get("/jobs").json()
    request = {"idempotency_key": "unchanged-plan", "reason": "same request"}
    for extra in ({"epochs": 99}, {"device": "cuda:0"}, {"artifact": {"untrusted": True}},
                  {"checkpoint_path": "not-read.pt"}, {"overrides": {}}, {"overrides": None}):
        for suffix in ("retry", "retry/validate"):
            response = client.post(f"/jobs/{source}/{suffix}", json={**request, **extra})
            assert response.status_code == 422, response.text
    assert calls == []
    assert client.get("/jobs").json() == jobs
    assert manager.order_path(source).read_bytes() == before
    response = client.post(f"/jobs/{source}/retry", json=request)
    assert response.status_code == 202, response.text
    target = response.json()["job_id"]
    assert _wait_terminal(client, target)["status"] == "failed"  # Deliberately failing fixture runner; no training.
    assert calls == [(source, request)]
    assert manager.order_path(source).read_bytes() == before
    assert json.loads(manager.order_path(target).read_bytes()) == json.loads(before)
    # Valid requests retain the original idempotency and fixed-plan semantics.
    replay = client.post(f"/jobs/{source}/retry", json=request)
    assert replay.status_code == 202 and replay.json()["idempotent_replay"]
    assert replay.json()["job_id"] == target and calls == [(source, request), (source, request)]
