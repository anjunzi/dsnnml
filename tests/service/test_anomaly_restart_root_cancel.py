"""Fresh root cancellation restart with actual owned worker; no training."""

import hashlib
import json
import os
import time

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.service import anomaly_search_admission as admission
from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD, FIELD
from dsnnml.service.app import create_app
from tests.service.test_anomaly_api import _dataset, _request
from tests.service.test_anomaly_search_cancellation import await_cancellation, ignore_cancellation


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job supervision")
@pytest.mark.parametrize("receipt", ["valid", "missing", "tampered"])
@pytest.mark.parametrize("forced", [False, True], ids=["cooperative", "forced"])
def test_root_cancel_restart_requires_stopped_receipt(tmp_path, monkeypatch, receipt, forced):
    path = tmp_path / "five.npz"
    arrays = _dataset(path)
    arrays["validation_windows"] = np.zeros((3, 8, 3), dtype=np.float32)
    np.savez(path, **arrays)
    body = _request(path)
    body.update(order_id="root-cancel", idempotency_key="root")
    artifact = body["data_bindings"]["detector.training_data"]
    artifact["metadata"]["contract_id"] = "window-anomaly-search-v1"
    artifact["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    body["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"] = dict(
        search_space={"lr": [.001]}, max_trials=1, timeout_seconds=60, seed=42)
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        manager = app.state.manager
        with monkeypatch.context() as patch:
            patch.setattr(admission, "execute_transformer_node", ignore_cancellation if forced else await_cancellation)
            if forced:
                from dsnnml.service import node_worker
                executor_type = node_worker.NodeProcessExecutor
                def bounded_executor(**kwargs):
                    return executor_type(cancel_grace_seconds=.1, **kwargs)
                patch.setattr(node_worker, "NodeProcessExecutor", bounded_executor)
            def interrupt(*args, **kwargs):
                raise SystemExit("interrupt before canceled status")
            patch.setattr(manager, "_finalize_canceled", interrupt)
            response = client.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            identifier = response.json()["job_id"]
            with manager._lock:
                future = manager._futures[identifier]
            workspace = manager.jobs_dir / identifier
            deadline = time.monotonic() + 15
            while not (workspace / "worker-ready").exists() and not future.done() and time.monotonic() < deadline:
                time.sleep(.02)
            assert (workspace / "worker-ready").exists()
            manager.cancel(identifier, reason="root cancellation")
            with pytest.raises(SystemExit, match="canceled status"):
                future.result(timeout=30)
        assert manager._orders.get_run(identifier)["status"] == "canceling"
    evidence = workspace / "supervised-anomaly-cancel.json"
    if receipt == "missing":
        evidence.unlink()
    elif receipt == "tampered":
        value = json.loads(evidence.read_text(encoding="utf-8"))
        value["request_sha256"] = "0" * 64
        evidence.write_text(json.dumps(value), encoding="utf-8")
    restarted = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(restarted):
        manager = restarted.state.manager
        final = manager._orders.get_run(identifier)
        assert final["status"] == ("canceled" if receipt == "valid" else "failed")
        assert ("anomaly_search_root_cancellation" in final) == (receipt == "valid")
        assert final["cancel_reason"] == "root cancellation"
        assert FIELD not in final and EXECUTION_FIELD not in final
        assert "anomaly_search_recovery_settlement" not in final
        manager._recover_orphans()
        assert manager._orders.get_run(identifier) == final
        assert manager._futures == {}
