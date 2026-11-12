"""Real HTTP multi-generation/only-delivery recovery, three CPU epochs total."""

import hashlib
import json
import os

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service import cnn_control_dispatch as dispatch
from dsnnml.service import run_delivery
from dsnnml.service.app import create_app
from dsnnml.service.cnn_control import execute_qualified_cnn_control
from dsnnml.service.cnn_control_budget import FIELD
from tests.service.test_cnn_control_config import configured
from tests.service.test_cnn_control_lifecycle import wait
from tests.service.test_cnn_control_numerical import _fail_after_second_epoch
from tests.service.test_cnn_control_retry_dispatch import _require_delivery_without_optimizer_step


def _fail_after_first_epoch(context, **kwargs):
    from dsnnml.training.resume_checkpoint import RunCheckpointStore

    original = RunCheckpointStore.save
    def save(store, payload, **options):
        result = original(store, payload, **options)
        if options["completed_epoch"] == 1:
            raise RuntimeError("first epoch committed before injected failure")
        return result
    RunCheckpointStore.save = save
    try:
        return execute_qualified_cnn_control(context, **kwargs)
    finally:
        RunCheckpointStore.save = original


@pytest.mark.parametrize("scenario", ["two_failures", "delivery_failure"])
@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned control training and recovery")
def test_http_generations_keep_progress_identity_and_root_budget(tmp_path, monkeypatch, scenario):
    order, config, _, _ = configured(tmp_path, monkeypatch)
    order["name"] = "minimal HTTP generations"
    arrays = {}
    for split in ("train", "validation", "test"):
        grid = np.arange(24, dtype=np.float32).reshape(2, 1, 3, 4) / 24
        arrays[split + "_grids"] = grid
        arrays[split + "_targets"] = grid.mean(axis=(2, 3))
    dataset = tmp_path / "tiny.npz"
    np.savez_compressed(dataset, **arrays)
    order["data_bindings"] = {"cnn.training_data": ArtifactRef.from_local_file(
        "tiny", dataset, kind="dataset", format="npz").to_dict()}
    finalizer = run_delivery.finalize_run_delivery
    if scenario == "two_failures":
        monkeypatch.setattr(dispatch, "execute_qualified_cnn_control", _fail_after_first_epoch)
    else:
        def reject_delivery(*args, **kwargs):
            raise RuntimeError("injected final delivery failure after training")
        monkeypatch.setattr(run_delivery, "finalize_run_delivery", reject_delivery)
    app = create_app(jobs_dir=tmp_path / "jobs", cnn_control_config=config)
    manager = app.state.manager
    try:
        with TestClient(app) as client:
            submitted = client.post("/production-orders", json=order)
            assert submitted.status_code == 202, submitted.text
            root_id = submitted.json()["job_id"]
            failed = wait(manager, root_id)
            assert failed["status"] == "failed" and "injected" in failed["error"], failed
            sources = [root_id]
            original_binding = manager._orders.get_run(root_id)[FIELD]["binding"]
            snapshots = {}
            def snapshot(identifier):
                directory = manager.jobs_dir / identifier / "checkpoints/in_progress"
                files = {str(path): hashlib.sha256(path.read_bytes()).hexdigest() for path in directory.iterdir()}
                assert files
                snapshots.update(files)
            snapshot(root_id)
            if scenario == "two_failures":
                monkeypatch.setattr(dispatch, "execute_qualified_cnn_control", _fail_after_second_epoch)
                response = client.post(f"/jobs/{root_id}/retry", json={"idempotency_key": "generation-2"})
                assert response.status_code == 202, response.text
                middle = response.json()["job_id"]
                failed = wait(manager, middle)
                assert failed["status"] == "failed" and "injected" in failed["error"], failed
                assert failed["attempt"] == 2 and failed["root_job_id"] == root_id
                snapshot(middle)
                sources.append(middle)
                monkeypatch.setattr(dispatch, "execute_qualified_cnn_control", execute_qualified_cnn_control)
            else:
                monkeypatch.setattr(run_delivery, "finalize_run_delivery", finalizer)
                monkeypatch.setattr(dispatch, "execute_qualified_cnn_control", _require_delivery_without_optimizer_step)
            response = client.post(f"/jobs/{sources[-1]}/retry", json={"idempotency_key": "finish"})
            assert response.status_code == 202, response.text
            identifier = response.json()["job_id"]
            completed = wait(manager, identifier)
            assert completed["status"] == "succeeded", completed
            assert completed["summary"]["resumed_from_epoch"] == (2 if scenario == "two_failures" else 3)
            assert completed["source_job_id"] == sources[-1] and completed["root_job_id"] == root_id
            assert completed["attempt"] == len(sources) + 1
            assert client.get(f"/jobs/{identifier}").json()["status"] == "succeeded"
            card = json.loads(manager.card_path(identifier).read_text(encoding="utf-8"))
            assert len(card["training"]["history"]) == 3
            onnx.checker.check_model(onnx.load(str(manager.model_path(identifier))))
            ledger = manager._orders.get_run(root_id)[FIELD]
            assert ledger["binding"] == original_binding and ledger["active"] is None
            assert len(ledger["operations"]) == len(sources) + 1
            assert all(op["state"] == "settled" for op in ledger["operations"].values())
            assert ledger["charged_ms"] == sum(op["charged_ms"] for op in ledger["operations"].values())
            from pathlib import Path
            assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest for path, digest in snapshots.items())
            replay = client.post(f"/jobs/{sources[-1]}/retry", json={"idempotency_key": "finish"})
            assert replay.status_code == 202 and replay.json()["idempotent_replay"]
            assert manager._orders.get_run(root_id)[FIELD] == ledger
    finally:
        manager.shutdown(wait=True)
