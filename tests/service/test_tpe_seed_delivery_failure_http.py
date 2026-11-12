"""HTTP-visible delivery failure closure, retaining completed training."""

import os

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows CPU delivery")
@pytest.mark.parametrize("stage", ["export", "publication"])
def test_delivery_failure_is_closed_without_discarding_training(tmp_path, monkeypatch, stage):
    from dsnnml.service import tpe_seed_root_execution as execution
    from dsnnml.service.node_runner import NodeExecutionError
    from dsnnml.service.tpe_seed_root_failure import close_seeded_root_training_failure
    from tests.service import test_tpe_seed_root_execution as fixtures
    from tests.service.test_tpe_seed_export_dispatch import _failed_export_worker
    from tests.service.test_tpe_seed_publication_dispatch import _partial_publication_worker
    from tests.service.test_tpe_seed_root_retry_bridge import _partial_actual_root

    original = fixtures.order_fixture
    def budget(path):
        order = original(path)
        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"].update(max_reserved_epochs=12, timeout_seconds=600)
        return order
    monkeypatch.setattr(fixtures, "order_fixture", budget)
    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_seeded_retry_enabled=True)
    with TestClient(app) as client:
        repository = fixtures.registered_root(tmp_path)
        monkeypatch.setattr(execution, "_seeded_root_worker", _partial_actual_root)
        with pytest.raises(NodeExecutionError):
            execution.execute_owned_seeded_root(repository, tmp_path, "run")
        close_seeded_root_training_failure(repository, tmp_path, "run", error="actual root failed")
        if stage == "export":
            monkeypatch.setattr("dsnnml.service.tpe_seed_export_dispatch._seeded_export_worker", _failed_export_worker)
        else:
            monkeypatch.setattr("dsnnml.service.tpe_seed_publication_dispatch._seeded_publication_worker",
                                _partial_publication_worker)
        response = client.post("/cnn/tpe/seeded/jobs/run/retry",
                               json={"idempotency_key": "export-failure", "reason": "continue"})
        assert response.status_code == 202, response.text
        run_id = response.json()["job_id"]
        with app.state.manager._lock:
            future = app.state.manager._futures[run_id]
        future.result(timeout=600)
        status = client.get("/jobs/" + run_id)
        assert status.status_code == 200, status.text
        assert status.json()["status"] == "failed", status.text
        assert ("owned ONNX failure" if stage == "export" else "owned partial publication failure") in status.json()["error"]
        assert client.get("/jobs/" + run_id + "/model").status_code != 200
        replay = client.post("/cnn/tpe/seeded/jobs/run/retry",
                             json={"idempotency_key": "export-failure", "reason": "continue"})
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == run_id and replay.json()["status"] == "failed"
        # Delivery-only recovery is covered separately with optimizer updates forbidden
        # in test_tpe_seed_delivery_recovery_http.py; closure itself never retrains.
