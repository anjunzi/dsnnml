"""Public negative admission probes: no worker or training dispatch."""

import json

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.job_manager import JobManager
from tests.service.test_cnn_control_config import configured
from tests.service.test_cnn_control_qualification import manifest


@pytest.mark.parametrize("fault", ["unconfigured", "revoked", "null", "forged", "custom_runner", "process"])
def test_public_control_rejects_without_creating_orders(tmp_path, monkeypatch, fault):
    order, config, path, plan = configured(tmp_path, monkeypatch)
    order["name"] = "controlled"
    if fault == "revoked":
        path.write_text(json.dumps(manifest(plan, "revoked")))
    elif fault == "null":
        order["training_control"] = None
    elif fault == "forged":
        order["training_control"]["qualified"] = True
    app = create_app(jobs_dir=tmp_path / "jobs", cnn_control_config=None if fault == "unconfigured" else config,
        runner=(lambda ctx: {}) if fault == "custom_runner" else None,
        execution_mode="process" if fault == "process" else "thread")
    manager = app.state.manager
    def forbidden(*args, **kwargs):
        pytest.fail("rejected order must not reach enqueue")
    monkeypatch.setattr(manager, "_enqueue_run", forbidden)
    with TestClient(app) as client:
        response = client.post("/production-orders", json=order)
        assert response.status_code == 422, response.text
        assert manager._orders.list_runs() == []
        assert manager.list_orders() == []
        capability = client.get("/capabilities/cnn-training-control").json()
        assert capability["retry_supported"] == capability["submission_supported"]
        if fault in {"unconfigured", "custom_runner", "process"}:
            assert capability["submission_supported"] is False


def test_controlled_failed_source_requires_retry_key(tmp_path, monkeypatch):
    order, config, _, _ = configured(tmp_path, monkeypatch)
    manager = JobManager(tmp_path / "jobs", cnn_control_config=config)
    try:
        monkeypatch.setattr(manager, "get", lambda _: {"job_id": "source", "status": "failed"})
        monkeypatch.setattr(manager._orders, "get_run_with_order", lambda _: {"order": order})
        with pytest.raises(ValueError, match="受控CNN恢复未通过"):
            manager.retry("source")
        assert manager._orders.list_runs() == []
    finally:
        manager.shutdown(wait=True)
