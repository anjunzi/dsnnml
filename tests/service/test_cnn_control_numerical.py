"""Two real CPU epochs, then isolated numerical probes; no recovery dispatch."""

import hashlib
import io
import json
import os
import time

import numpy as np
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service import cnn_control_dispatch
from dsnnml.service.cnn_control_numerical import preview_control_numerical
from dsnnml.service.job_manager import JobManager
from tests.service.test_cnn_control_config import configured


def _fail_after_second_epoch(context, **kwargs):
    from dsnnml.service.cnn_control import execute_qualified_cnn_control
    from dsnnml.training.resume_checkpoint import RunCheckpointStore

    original = RunCheckpointStore.save
    def save(store, payload, **options):
        result = original(store, payload, **options)
        if options["completed_epoch"] == 2:
            raise RuntimeError("controlled checkpoint committed before injected failure")
        return result
    RunCheckpointStore.save = save
    try:
        return execute_qualified_cnn_control(context, **kwargs)
    finally:
        RunCheckpointStore.save = original


@pytest.mark.skipif(os.name != "nt", reason="Windows owned control checkpoint source")
def test_real_failed_control_checkpoint_validates_and_rejects_bad_numerics(tmp_path, monkeypatch):
    order, config, _, _ = configured(tmp_path, monkeypatch)
    order["name"] = "two epoch checkpoint source"
    arrays = {}
    for split in ("train", "validation", "test"):
        grid = np.arange(24, dtype=np.float32).reshape(2, 1, 3, 4) / 24
        arrays[split + "_grids"] = grid
        arrays[split + "_targets"] = grid.mean(axis=(2, 3))
    dataset = tmp_path / "tiny.npz"
    np.savez_compressed(dataset, **arrays)
    order["data_bindings"] = {"cnn.training_data": ArtifactRef.from_local_file(
        "tiny", dataset, kind="dataset", format="npz").to_dict()}
    monkeypatch.setattr(cnn_control_dispatch, "execute_qualified_cnn_control", _fail_after_second_epoch)
    manager = JobManager(tmp_path / "jobs", cnn_control_config=config)
    try:
        info, _, _ = manager.submit_production_order(order=order)
        run_id = info["job_id"]
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            info = manager.get(run_id)
            if info["status"] not in ("pending", "running", "canceling"):
                break
            time.sleep(.05)
        assert info["status"] == "failed" and "injected failure" in info["error"], info
        before = manager._orders.get_run_with_order(run_id)
        root = manager.jobs_dir / run_id
        pointer, = (root / "checkpoints/in_progress").glob("*-resume.json")
        pointer_raw = pointer.read_bytes()
        manifest = json.loads(pointer_raw)
        checkpoint = pointer.parent / manifest["checkpoint_file"]
        raw = checkpoint.read_bytes()
        load = torch.load
        monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("deserialization must be isolated"))
        report = preview_control_numerical(manager._orders, run_id, config)
        assert report["numerical_status"] == "verified"
        assert report["completed_epoch"] == 2 and report["total_epochs"] == 3
        assert report["control_stopped"] is False and report["training_ready"] is False
        assert report["checkpoint_sha256"] == hashlib.sha256(raw).hexdigest()
        assert pointer.read_bytes() == pointer_raw and checkpoint.read_bytes() == raw
        for fault in ("adam_step", "history", "model_nan"):
            payload = load(io.BytesIO(raw), map_location="cpu", weights_only=True)
            if fault == "adam_step":
                next(iter(payload["optimizer_state_dict"]["state"].values()))["step"] += 1
            elif fault == "history":
                payload["history"][0]["control_outcome"] = "accepted"
            else:
                next(iter(payload["model_state_dict"].values())).fill_(float("nan"))
            stream = io.BytesIO()
            torch.save(payload, stream)
            changed = stream.getvalue()
            checkpoint.write_bytes(changed)
            pointer.write_text(json.dumps({**manifest, "size_bytes": len(changed),
                "sha256": hashlib.sha256(changed).hexdigest()}))
            with pytest.raises(ValueError, match="source invalid"):
                preview_control_numerical(manager._orders, run_id, config)
            checkpoint.write_bytes(raw)
            pointer.write_bytes(pointer_raw)
        assert manager._orders.get_run_with_order(run_id) == before
        assert len(manager.list()) == 1
    finally:
        manager.shutdown(wait=True)
