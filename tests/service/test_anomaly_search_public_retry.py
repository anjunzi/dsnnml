"""Public new→failed→retry chain: source one epoch, retry one epoch, CPU."""

import hashlib
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml._paths import io_path
from dsnnml.service import anomaly_search_admission as admission
from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD, FIELD
from dsnnml.service.app import create_app
from tests.service.test_anomaly_api import _dataset, _request
from tests.service.test_anomaly_stopped_sources import train_one_epoch_then_fail


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job supervision")
def test_public_failed_search_retry_is_paid_once_and_resumes(tmp_path, monkeypatch):
    path = tmp_path / "five.npz"
    arrays = _dataset(path)
    arrays["validation_windows"] = np.random.default_rng(123).normal(size=(3, 8, 3)).astype(np.float32)
    np.savez(path, **arrays)
    body = _request(path)
    body.update(order_id="public-retry", idempotency_key="source")
    artifact = body["data_bindings"]["detector.training_data"]
    artifact["metadata"]["contract_id"] = "window-anomaly-search-v1"
    artifact["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    body["recipe_snapshot"]["nodes"][0]["parameters"].update(epochs=2, batch_size=16,
        hpo=dict(search_space={"lr": [.001]}, max_trials=1, timeout_seconds=60, seed=42))
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        original = admission.execute_transformer_node
        monkeypatch.setattr(admission, "execute_transformer_node", train_one_epoch_then_fail)
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        source_id = response.json()["job_id"]
        manager = app.state.manager
        def wait(identifier):
            with manager._lock:
                future = manager._futures.get(identifier)
            if future is not None:
                future.result(timeout=60)
            return manager._orders.get_run(identifier)
        assert wait(source_id)["status"] == "failed"
        monkeypatch.setattr(admission, "execute_transformer_node", original)
        before = manager._orders.get_run(source_id)
        request = {"idempotency_key": "recover-once", "reason": "public recovery test"}
        report = client.post(f"/jobs/{source_id}/retry/validate", json=request)
        assert report.status_code == 200 and report.json()["checkpoint_eligibility"] == "not_evaluated"
        assert manager._orders.get_run(source_id) == before
        # Corrupt only this test's checkpoint after a real supervised failure.
        # The actual isolated preview must reject it and settle its own cost.
        # Fault injection must support the same long workspaces as production IO.
        checkpoint = next(io_path(manager.jobs_dir / source_id / "anomaly-search/trial-001/checkpoints/in_progress").glob("*.pt"))
        checkpoint_bytes = checkpoint.read_bytes()
        expected_child = "retry-" + hashlib.sha256((source_id + "\0" + request["idempotency_key"]).encode()).hexdigest()[:20]
        try:
            checkpoint.write_bytes(checkpoint_bytes + b"corrupt-test-checkpoint")
            rejected = client.post(f"/jobs/{source_id}/retry", json=request)
            assert rejected.status_code == 409, rejected.text
            assert rejected.json()["error"]["code"] == "HPO_RECOVERY_NOT_READY"
            rejected_root = manager._orders.get_run(source_id)
            failed_budget = rejected_root[FIELD]
            assert failed_budget["last"]["outcome"] == "failed"
            assert failed_budget["last"]["elapsed_seconds"] > 0
            assert failed_budget["charged_seconds"] > 0
            assert failed_budget["active"] is None
            assert rejected_root.get(EXECUTION_FIELD) is None
            assert manager._orders.get_run(expected_child) is None
            assert manager._futures == {}
        finally:
            checkpoint.write_bytes(checkpoint_bytes)
        response = client.post(f"/jobs/{source_id}/retry", json=request)
        assert response.status_code == 202, response.text
        assert response.json()["idempotent_replay"] is False
        child_id = response.json()["job_id"]
        final = wait(child_id)
        assert final["status"] == "succeeded", final.get("error")
        assert final["anomaly_search_recovery_settlement"]["outcome"] == "succeeded"
        root = manager._orders.get_run(source_id)
        assert root[EXECUTION_FIELD] is None and root[FIELD]["charged_seconds"] > 0
        assert root[FIELD]["charged_seconds"] > failed_budget["charged_seconds"]
        repeat = client.post(f"/jobs/{source_id}/retry", json=request)
        assert repeat.status_code == 202 and repeat.json()["job_id"] == child_id
        assert repeat.json()["idempotent_replay"] is True
        assert manager._orders.get_run(source_id) == root
        conflict = client.post(f"/jobs/{source_id}/retry", json={**request, "reason": "different"})
        assert conflict.status_code == 409
        assert manager._orders.get_run(source_id) == root
