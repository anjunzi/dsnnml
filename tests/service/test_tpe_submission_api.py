"""Opt-in HTTP root submission with real minimal CPU delivery and replay."""

import os

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_data_access import TPEDataAccessDenied
from dsnnml.service.tpe_manager import TPERuntimeUnavailable
from tests.service.test_tpe_admission import prepared

URL = "/cnn/tpe/orders"


def test_submission_is_disabled_by_default(tmp_path):
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        order, _, _ = prepared(tmp_path)
        response = client.post(URL, json={**order, "idempotency_key": "one"})
        assert response.status_code == 503 and response.json()["error"]["code"] == "TPE_SUBMISSION_DISABLED"
        assert not app.state.manager._orders.list_runs()
        assert client.get("/capabilities/cnn-tpe").json()["training_submission_enabled"] is False


@pytest.mark.parametrize("flag,roots", [(True, []), (1, []), ("true", [])])
def test_invalid_operator_config_fails_before_manager_creation(tmp_path, flag, roots):
    with pytest.raises(ValueError):
        create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=roots, tpe_submission_enabled=flag)
    assert not (tmp_path / "jobs").exists()


@pytest.mark.parametrize("error,status,code", [
    (TPEDataAccessDenied("private-path"), 403, "TPE_DATA_ACCESS_DENIED"),
    (TPERuntimeUnavailable("private-path"), 503, "TPE_RUNTIME_UNAVAILABLE"),
    (OrderConflictError("private-path"), 409, "ORDER_CONFLICT"),
    (ValueError("private-path"), 422, "TPE_SUBMISSION_INVALID"),
    (RuntimeError("private-path"), 500, "TPE_SUBMISSION_FAILED"),
])
def test_submission_error_mapping_is_sanitized(tmp_path, monkeypatch, error, status, code):
    from dsnnml.service import tpe_submission_api

    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
    with TestClient(app) as client:
        order, _, _ = prepared(tmp_path)

        def fail(*a, **k):
            raise error

        monkeypatch.setattr(tpe_submission_api, "submit_configured", fail)
        response = client.post(URL, json={**order, "idempotency_key": "one"})
        assert response.status_code == status and response.json()["error"]["code"] == code
        assert "private-path" not in response.text and not app.state.manager._orders.list_runs()


@pytest.mark.skipif(os.name != "nt", reason="Real minimal CPU HTTP lifecycle")
def test_real_http_submission_delivery_and_idempotent_replay(tmp_path):
    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
    with TestClient(app) as client:
        order, _, _ = prepared(tmp_path)
        body = {**order, "created_by": "http-user", "idempotency_key": "one"}
        capabilities = client.get("/capabilities/cnn-tpe").json()
        assert capabilities["training_submission_enabled"] and capabilities["submission_endpoint"] == URL
        response = client.post(URL, json=body)
        assert response.status_code == 202, response.text
        initial = response.json()
        assert not initial["idempotent_replay"]
        manager = app.state.manager
        with manager._lock:
            future = manager._futures[initial["job_id"]]
        future.result(timeout=180)
        job_url = "/jobs/" + initial["job_id"]
        state = client.get(job_url).json()
        assert state["status"] == "succeeded"
        card = client.get(job_url + "/card")
        assert card.status_code == 200 and card.json()["acceptance"] == state["acceptance"]
        model = client.get(job_url + "/model")
        assert model.status_code == 200 and model.content
        replay = client.post(URL, json=body)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == initial["job_id"]
        record = manager._orders.get_run_with_order(initial["job_id"])
        assert record["order"]["created_by"] == "http-user"
        assert len(manager._orders.list_runs()) == 1 and not manager._futures


@pytest.mark.skipif(os.name != "nt", reason="Real isolated data observation before queue rejection")
def test_http_queue_failure_preserves_registered_run_and_replay(tmp_path, monkeypatch):
    from tests.service.test_cnn_progress_inspection import _files

    app = create_app(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
    with TestClient(app) as client:
        manager = app.state.manager
        order, _, _ = prepared(tmp_path)
        body = {**order, "idempotency_key": "queue-failure"}
        calls = []

        def reject(*args, **kwargs):
            calls.append(args)
            raise RuntimeError("private queue failure")

        monkeypatch.setattr(manager._pool, "submit", reject)
        response = client.post(URL, json=body)
        assert response.status_code == 500
        assert response.json()["error"]["code"] == "TPE_SUBMISSION_FAILED"
        assert "private queue failure" not in response.text
        runs = manager._orders.list_runs()
        assert len(runs) == 1 and len(calls) == 1
        run = runs[0]
        assert run["status"] == "pending"
        assert not manager._futures and not manager._cancel_tokens
        files = _files(manager.jobs_dir / run["job_id"])
        monkeypatch.setattr("dsnnml.service.tpe_data_preview.inspect_isolated",
                            lambda *a, **k: pytest.fail("replay reobserved data"))
        replay = client.post(URL, json=body)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == run["job_id"]
        assert len(calls) == 1 and len(manager._orders.list_runs()) == 1
        assert manager._orders.get_run(run["job_id"]) == run
        assert _files(manager.jobs_dir / run["job_id"]) == files
        state = client.get("/jobs/" + run["job_id"]).json()
        assert state["status"] == "pending"
        assert state["runtime_observation"]["coordination_required"] is True
        assert not manager._futures and not manager._cancel_tokens
