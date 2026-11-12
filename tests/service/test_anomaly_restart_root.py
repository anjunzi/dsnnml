"""Fresh search delivery restart, one CPU epoch per case."""

import hashlib
import json
import os

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.service import anomaly_search_admission as admission
from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD, FIELD
from dsnnml.service.app import create_app
from dsnnml.service.job_manager import JobManager
from tests.service.test_anomaly_api import _dataset, _request


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job supervision")
@pytest.mark.parametrize("scenario", ["valid", "corrupted", "acceptance_interrupted", "commit_interrupted"])
def test_fresh_search_restart_requires_verified_delivery(tmp_path, monkeypatch, scenario):
    corrupt = scenario == "corrupted"
    path = tmp_path / "five.npz"
    arrays = _dataset(path)
    arrays["validation_windows"] = np.random.default_rng(123).normal(size=(3, 8, 3)).astype(np.float32)
    np.savez(path, **arrays)
    body = _request(path)
    body.update(order_id="root-restart", idempotency_key="root")
    body["acceptance_criteria"] = [dict(criterion_id="fpr", metric="false_positive_rate",
        operator="lte", threshold=1.0, scope="end_to_end", unit="1", required=True)]
    artifact = body["data_bindings"]["detector.training_data"]
    artifact["metadata"]["contract_id"] = "window-anomaly-search-v1"
    artifact["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    body["recipe_snapshot"]["nodes"][0]["parameters"].update(epochs=1, batch_size=16,
        hpo=dict(search_space={"lr": [.001]}, max_trials=1, timeout_seconds=60, seed=42))
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        with monkeypatch.context() as patch:
            def interrupt(*args, **kwargs):
                raise SystemExit("interrupt before acceptance")
            patch.setattr(JobManager, "_apply_acceptance", interrupt)
            response = client.post("/production-orders", json=body)
            assert response.status_code == 202, response.text
            identifier = response.json()["job_id"]
            manager = app.state.manager
            with manager._lock:
                future = manager._futures.get(identifier)
            assert future is not None
            with pytest.raises(SystemExit, match="before acceptance"):
                future.result(timeout=45)
        assert manager._orders.get_run(identifier)["status"] == "running"
        if corrupt:
            model = manager.jobs_dir / identifier / "onnx/blackbox_step.onnx"
            model.write_bytes(b"x" * model.stat().st_size)
    def forbidden(*args, **kwargs):
        raise AssertionError("restart must not launch fresh training")
    monkeypatch.setattr(admission, "execute_supervised_anomaly_new", forbidden)
    if scenario in {"acceptance_interrupted", "commit_interrupted"}:
        from dsnnml.service.anomaly_restart_delivery import reconcile_success
        observed = manager._orders.get_run(identifier)
        workspace = manager.jobs_dir / identifier
        base = (workspace / "anomaly/card.json").read_bytes()
        with monkeypatch.context() as patch:
            if scenario == "acceptance_interrupted":
                original = manager._apply_acceptance
                def after_acceptance(*args, **kwargs):
                    original(*args, **kwargs)
                    raise SystemExit("interrupted restart finalization")
                patch.setattr(manager, "_apply_acceptance", after_acceptance)
            else:
                original = manager._orders._upsert_run
                def before_commit(connection, info):
                    original(connection, info)
                    assert info["status"] == "succeeded"
                    card = json.loads((workspace / "card.json").read_text(encoding="utf-8"))
                    assert card["acceptance"]["status"] == "passed"
                    raise SystemExit("interrupted restart finalization")
                patch.setattr(manager._orders, "_upsert_run", before_commit)
            with pytest.raises(SystemExit, match="restart finalization"):
                reconcile_success(manager, observed, finished_at="test")
        assert manager._orders.get_run(identifier) == observed
        assert (workspace / "anomaly/card.json").read_bytes() == base
        assert list(workspace.glob(".restart-card-*.json")) == []
    restarted = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(restarted):
        manager = restarted.state.manager
        final = manager._orders.get_run(identifier)
        assert final["status"] == ("failed" if corrupt else "succeeded"), final
        assert FIELD not in final and EXECUTION_FIELD not in final
        assert "anomaly_search_recovery_settlement" not in final
        if not corrupt:
            card = json.loads((manager.jobs_dir / identifier / "card.json").read_text(encoding="utf-8"))
            assert final["acceptance_status"] == "passed"
            assert card["acceptance"] == final["acceptance"] == final["summary"]["acceptance"]
        manager._recover_orphans()
        assert manager._orders.get_run(identifier) == final
        assert manager._futures == {}
