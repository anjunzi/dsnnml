"""Independent seeded root HTTP gate; no retry route is opened."""

import os

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.job_manager import JobManager
from dsnnml.service.tpe_public_admission import submit_seeded_configured
from dsnnml.service.tpe_seed_submission_schema import SeededTPEOrderSubmit
from tests.service.test_tpe_seed_admission import prepared


@pytest.mark.parametrize("single_enabled", [False, True])
def test_single_gate_cannot_enable_seeded_submission(tmp_path, monkeypatch, single_enabled):
    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_submission_enabled=single_enabled)
    body = {**prepared(tmp_path), "idempotency_key": "one"}
    monkeypatch.setattr("dsnnml.service.tpe_public_admission.submit", lambda *a, **k: pytest.fail("disabled submit"))
    with TestClient(app) as client:
        response = client.post("/cnn/tpe/seeded/orders", json=body)
        assert response.status_code == 503
        assert not app.state.manager._orders.list_runs()


@pytest.mark.parametrize("enabled,roots", [(True, False), (1, True), ("true", True)])
def test_invalid_server_configuration_rejected(tmp_path, enabled, roots):
    with pytest.raises(ValueError, match="seeded TPE"):
        create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path] if roots else [],
                   tpe_seeded_submission_enabled=enabled)


@pytest.mark.parametrize("field,value", [("enabled", True), ("device", "cuda:0"),
    ("requested_delivery_format", "fmu"), ("idempotency_key", " ")])
def test_invalid_request_cannot_reach_admission(tmp_path, monkeypatch, field, value):
    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_seeded_submission_enabled=True)
    body = {**prepared(tmp_path), "idempotency_key": "one", field: value}
    monkeypatch.setattr("dsnnml.service.tpe_submission_api.submit_seeded_configured",
                        lambda *a, **k: pytest.fail("invalid request reached admission"))
    with TestClient(app) as client:
        assert client.post("/cnn/tpe/seeded/orders", json=body).status_code == 422
        assert not app.state.manager._orders.list_runs()


@pytest.mark.parametrize("fault", ["repetitions", "options"])
def test_mutated_schema_instance_is_revalidated(tmp_path, monkeypatch, fault):
    manager = JobManager(tmp_path)
    try:
        body = SeededTPEOrderSubmit.model_validate({**prepared(tmp_path), "idempotency_key": "one"})
        if fault == "options":
            body.delivery_options["fmu"] = True
        else:
            body.recipe_snapshot["nodes"][0]["parameters"]["hpo"]["repetitions"]["training_seeds"] = [True]
        monkeypatch.setattr("dsnnml.service.tpe_public_admission.submit", lambda *a, **k: pytest.fail("invalid mapped body"))
        with pytest.raises(ValueError):
            submit_seeded_configured(manager, body, enabled=True, data_roots=[tmp_path])
        assert not manager._orders.list_runs()
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Actual HTTP isolated observation and CPU lifecycle")
@pytest.mark.parametrize("long_workspace", [False, True])
def test_real_seeded_http_submission_and_completed_replay(tmp_path, monkeypatch, long_workspace):
    if long_workspace:
        tmp_path = tmp_path / ("long-workspace-" + "w" * 24)
        tmp_path.mkdir()
    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_seeded_submission_enabled=True)
    body = {**prepared(tmp_path), "idempotency_key": "http-seeded", "created_by": "external-user"}
    body["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 300
    with TestClient(app) as client:
        response = client.post("/cnn/tpe/seeded/orders", json=body)
        assert response.status_code == 202, response.text
        reference = response.json()
        assert not reference["idempotent_replay"]
        manager = app.state.manager
        run_id = reference["job_id"]
        with manager._lock:
            future = manager._futures[run_id]
        future.result(timeout=420)
        assert client.get("/jobs/" + run_id).json()["status"] == "succeeded"
        assert manager._orders.get_run_with_order(run_id)["order"]["created_by"] == "external-user"
        monkeypatch.setattr("dsnnml.service.tpe_data_preview.inspect_isolated",
                            lambda *a, **k: pytest.fail("replay reopened data"))
        monkeypatch.setattr(manager, "_enqueue_run", lambda *a, **k: pytest.fail("replay dispatched"))
        replay = client.post("/cnn/tpe/seeded/orders", json=body)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == run_id and len(manager._orders.list_runs()) == 1
        assert client.post("/cnn/tpe/orders", json=body).status_code == 422
