"""HTTP observes settled finalization failure; replay cannot redispatch."""

import os

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import tpe_completion
from dsnnml.service.app import create_app
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_admission import prepared


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
def test_real_http_finalization_failure_and_restart_preserve_evidence(tmp_path, monkeypatch):
    options = dict(jobs_dir=tmp_path / "jobs", tpe_data_roots=[tmp_path], tpe_submission_enabled=True)
    acceptance = tpe_completion.evaluate_acceptance
    failures = []

    def fail_once(*args, **kwargs):
        result = acceptance(*args, **kwargs)
        if not failures:
            failures.append(True)
            raise TimeoutError("injected final acceptance timeout")
        return result

    monkeypatch.setattr(tpe_completion, "evaluate_acceptance", fail_once)
    with TestClient(create_app(**options)) as client:
        order, _, _ = prepared(tmp_path)
        body = {**order, "idempotency_key": "finalization-failure"}
        submitted = client.post("/cnn/tpe/orders", json=body)
        assert submitted.status_code == 202, submitted.text
        run_id = submitted.json()["job_id"]
        manager = client.app.state.manager
        with manager._lock:
            future = manager._futures[run_id]
        future.result(timeout=180)
        final = manager._orders.get_run(run_id)
        assert failures and final["status"] == "failed"
        assert final["tpe_finalization"]["phase"] == "failed"
        assert final["tpe_publication_settlement"]["phase"] == "published"
        root = manager.jobs_dir / run_id
        snapshot = _files(root)
        replay = client.post("/cnn/tpe/orders", json=body)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["job_id"] == run_id
        assert not manager._futures
        assert _files(root) == snapshot and manager._orders.get_run(run_id) == final
    with TestClient(create_app(**options)) as client:
        manager = client.app.state.manager
        response = client.get("/jobs/" + run_id)
        assert response.status_code == 200 and response.json()["status"] == "failed"
        assert client.get("/jobs/" + run_id + "/card").status_code == 409
        assert client.get("/jobs/" + run_id + "/model").status_code == 409
        assert not manager._futures
        assert manager._orders.get_run(run_id) == final and _files(root) == snapshot
