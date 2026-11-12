"""Actual import receipt survives a database rollback without granting retry."""

import json
import os
import sqlite3

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows CPU import and HTTP")
def test_import_receipt_before_database_commit_requires_coordination(tmp_path, monkeypatch):
    from dsnnml.service import tpe_seed_root_execution as execution
    from dsnnml.service.node_runner import NodeExecutionError
    from dsnnml.service.tpe_seed_root_failure import close_seeded_root_training_failure
    from tests.service import test_tpe_seed_root_execution as fixtures
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_tpe_seed_export_dispatch import _failed_export_worker
    from tests.service.test_tpe_seed_root_retry_bridge import _partial_actual_root

    original_order = fixtures.order_fixture
    def order(path):
        value = original_order(path)
        value["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"].update(max_reserved_epochs=12, timeout_seconds=3600)
        return value
    monkeypatch.setattr(fixtures, "order_fixture", order)
    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_seeded_retry_enabled=True)
    with TestClient(app) as client:
        repository = fixtures.registered_root(tmp_path)
        monkeypatch.setattr(execution, "_seeded_root_worker", _partial_actual_root)
        with pytest.raises(NodeExecutionError):
            execution.execute_owned_seeded_root(repository, tmp_path, "run")
        close_seeded_root_training_failure(repository, tmp_path, "run", error="root failed")

        def await_job(run_id):
            with app.state.manager._lock:
                future = app.state.manager._futures.get(run_id)
            if future is not None:
                future.result(timeout=3600)
            response = client.get("/jobs/" + run_id)
            assert response.status_code == 200, response.text
            return response.json()

        monkeypatch.setattr("dsnnml.service.tpe_seed_export_dispatch._seeded_export_worker", _failed_export_worker)
        response = client.post("/cnn/tpe/seeded/jobs/run/retry", json={"idempotency_key": "first"})
        assert response.status_code == 202, response.text
        parent = response.json()["job_id"]
        assert await_job(parent)["status"] == "failed"
        ancestors = {key: _files(tmp_path / key) for key in ("run", parent)}
        original_connect = sqlite3.connect
        published = []

        class RollbackAfterImport(sqlite3.Connection):
            def execute(self, sql, parameters=()):
                result = super().execute(sql, parameters)
                if "INSERT INTO training_runs" in sql and len(parameters) == 5:
                    run = json.loads(parameters[2])
                    if run.get("tpe_seed_delivery_recovery", {}).get("phase") == "delivery_ready":
                        path = tmp_path / run["job_id"] / "seeded-tpe-delivery-recovery.json"
                        published.append(path.read_bytes())
                        # SQL really executed; the context manager must roll it
                        # back while the already-published receipt stays intact.
                        raise sqlite3.OperationalError("injected import transaction rollback")
                return result

        def connect(*args, **kwargs):
            kwargs["factory"] = RollbackAfterImport
            return original_connect(*args, **kwargs)

        url = "/cnn/tpe/seeded/jobs/" + parent + "/retry"
        body = {"idempotency_key": "import-commit-fault"}
        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, "connect", connect)
            response = client.post(url, json=body)
            assert response.status_code == 202, response.text
            child = response.json()["job_id"]
            assert await_job(child)["status"] == "running"
        assert len(published) == 1
        receipt = tmp_path / child / "seeded-tpe-delivery-recovery.json"
        assert receipt.read_bytes() == published[0]
        terminal = json.loads(published[0])["terminal"]
        assert terminal["phase"] == "delivery_ready" and terminal["reserved_epochs"] == 9
        assert terminal["training_performed"] is False
        assert terminal["numerical_source_run_id"] == parent
        assert not list((tmp_path / child).rglob("*.onnx"))
        assert not (tmp_path / child / "seeded-tpe-delivery-import-failure-completion").exists()
        snapshot = _files(tmp_path / child)
        replay = client.post(url, json=body)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"], replay.text
        assert replay.json()["job_id"] == child and replay.json()["status"] == "running"
        rejected = client.post("/cnn/tpe/seeded/jobs/" + child + "/retry", json={"idempotency_key": "unsafe"})
        assert rejected.status_code == 409, rejected.text
        assert _files(tmp_path / child) == snapshot
        for key, files in ancestors.items():
            assert _files(tmp_path / key) == files
