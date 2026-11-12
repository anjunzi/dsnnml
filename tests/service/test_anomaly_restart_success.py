"""Real successful recovery interrupted before settlement; two CPU epochs."""

import hashlib
import json
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.service import anomaly_preview_budget as budget
from dsnnml.service import anomaly_search_admission as admission
from dsnnml.service.app import create_app
from tests.service.test_anomaly_api import _dataset, _request
from tests.service.test_anomaly_stopped_sources import train_one_epoch_then_fail


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job supervision")
@pytest.mark.parametrize("interruption", ["before", "settled", "corrupted"])
def test_restart_finalizes_real_delivery_without_retraining(tmp_path, monkeypatch, interruption):
    path = tmp_path / "five.npz"
    arrays = _dataset(path)
    arrays["validation_windows"] = np.random.default_rng(123).normal(size=(3, 8, 3)).astype(np.float32)
    np.savez(path, **arrays)
    body = _request(path)
    body.update(order_id="restart-success", idempotency_key="source")
    body["acceptance_criteria"] = [dict(criterion_id="fpr", metric="false_positive_rate",
        operator="lte", threshold=1.0, scope="end_to_end", unit="1", required=True)]
    artifact = body["data_bindings"]["detector.training_data"]
    artifact["metadata"]["contract_id"] = "window-anomaly-search-v1"
    artifact["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    body["recipe_snapshot"]["nodes"][0]["parameters"].update(epochs=2, batch_size=16,
        hpo=dict(search_space={"lr": [.001]}, max_trials=1, timeout_seconds=90, seed=42))
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        manager = app.state.manager
        def wait(identifier):
            with manager._lock:
                future = manager._futures.get(identifier)
            if future is not None:
                future.result(timeout=60)
        with monkeypatch.context() as patch:
            patch.setattr(admission, "execute_transformer_node", train_one_epoch_then_fail)
            response = client.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            wait(source)
        assert manager._orders.get_run(source)["status"] == "failed"
        original_settle = budget.settle_recovery_exit
        with monkeypatch.context() as patch:
            def interrupt(*args, **kwargs):
                assert kwargs["outcome"] == "succeeded"
                if interruption == "settled":
                    original_settle(*args, **kwargs)
                raise SystemExit("interrupt successful delivery before settlement")
            patch.setattr(budget, "settle_recovery_exit", interrupt)
            response = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "recover", "reason": "test"})
            assert response.status_code == 202, response.text
            identifier = response.json()["job_id"]
            with pytest.raises(SystemExit, match="successful delivery"):
                wait(identifier)
        assert manager._orders.get_run(identifier)["status"] == "running"
        before = manager._orders.get_run(source)[budget.FIELD]["charged_seconds"]
        original_root = manager._orders.get_run(source)
        if interruption == "corrupted":
            model = manager.jobs_dir / identifier / "onnx/blackbox_step.onnx"
            model.write_bytes(b"x" * model.stat().st_size)
    # Restart performs no training: forbid even entering the supervised runner.
    def forbidden(*args, **kwargs):
        raise AssertionError("restart must not train")
    monkeypatch.setattr(admission, "execute_supervised_anomaly_recovery", forbidden)
    restarted = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(restarted):
        manager = restarted.state.manager
        final = manager._orders.get_run(identifier)
        root = manager._orders.get_run(source)
        if interruption == "corrupted":
            assert final["status"] == "failed", final
            assert "anomaly_search_recovery_settlement" not in final
            assert root == original_root and root[budget.EXECUTION_FIELD] is not None
        else:
            assert final["status"] == "succeeded", final
            assert final["anomaly_search_recovery_settlement"]["outcome"] == "succeeded"
            assert root[budget.EXECUTION_FIELD] is None
            if interruption == "settled":
                assert root == original_root
            else:
                assert root[budget.FIELD]["charged_seconds"] > before
            card = json.loads((manager.jobs_dir / identifier / "card.json").read_text(encoding="utf-8"))
            assert card["acceptance"] == final["acceptance"] == final["summary"]["acceptance"]
            assert final["acceptance_status"] == final["acceptance"]["status"] == "passed"
        manager._recover_orphans()
        assert manager._orders.get_run(source) == root
        assert manager._orders.get_run(identifier) == final
        assert manager._futures == {}
