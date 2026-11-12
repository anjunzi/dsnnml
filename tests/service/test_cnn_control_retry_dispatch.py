"""Actual 2+1 CPU recovery/owned settlement via internal dispatch, not HTTP retry."""

import hashlib
import json
import os
import time
from pathlib import Path

import numpy as np
import onnx
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service import cnn_control_dispatch as dispatch
from dsnnml.service.cnn_control import execute_qualified_cnn_control
from dsnnml.service.cnn_control_authority import reconstruct_control_attempt
from dsnnml.service.cnn_control_budget import FIELD, reserve_remaining_control_budget
from dsnnml.service.cnn_control_numerical import preview_control_numerical
from dsnnml.service.cnn_control_order import plan_order_control
from dsnnml.service.cnn_control_retry_admission import (
    inspect_registered_control_retry,
    prepare_control_retry_admission,
)
from dsnnml.service.job_manager import JobManager
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import AuthorityChangedError
from dsnnml.service.runner import JobContext
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_cnn_control_config import configured
from tests.service.test_cnn_control_numerical import _fail_after_second_epoch


def _require_delivery_without_optimizer_step(context, **kwargs):
    import torch

    original = torch.optim.Adam.step
    def forbidden(*args, **kw):
        raise AssertionError("delivery-only recovery attempted a weight update")
    torch.optim.Adam.step = forbidden
    try:
        return execute_qualified_cnn_control(context, **kwargs)
    finally:
        torch.optim.Adam.step = original


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned control training and recovery")
def test_actual_retry_dispatch_restores_pinned_parent_and_spends_root_remainder(tmp_path, monkeypatch):
    order, config, _, _ = configured(tmp_path, monkeypatch)
    order["name"] = "supervised retry source"
    arrays = {}
    for split in ("train", "validation", "test"):
        grid = np.arange(24, dtype=np.float32).reshape(2, 1, 3, 4) / 24
        arrays[split + "_grids"] = grid
        arrays[split + "_targets"] = grid.mean(axis=(2, 3))
    dataset = tmp_path / "tiny.npz"
    np.savez_compressed(dataset, **arrays)
    order["data_bindings"] = {"cnn.training_data": ArtifactRef.from_local_file(
        "tiny", dataset, kind="dataset", format="npz").to_dict()}
    monkeypatch.setattr(dispatch, "execute_qualified_cnn_control", _fail_after_second_epoch)
    manager = JobManager(tmp_path / "jobs", cnn_control_config=config)
    try:
        info, _, _ = manager.submit_production_order(order=order)
        origin = info["job_id"]
        deadline = time.monotonic() + 60
        while time.monotonic() < deadline:
            info = manager.get(origin)
            if info["status"] not in ("pending", "running", "canceling"):
                break
            time.sleep(.05)
        assert info["status"] == "failed" and "injected failure" in info["error"], info
        repository = manager._orders
        report = preview_control_numerical(repository, origin, config)
        assert report["completed_epoch"] == 2
        parent = repository.get_run_with_order(origin)
        before = parent["run"][FIELD]
        source_files = {str(p): p.read_bytes() for p in (manager.jobs_dir / origin / "checkpoints/in_progress").iterdir()}
        # Prepare an internal running attempt, without enabling manager.retry.
        retry_id = "controlled-retry"
        workspace = manager.jobs_dir / retry_id
        workspace.mkdir()
        run = {"job_id": retry_id, "root_job_id": origin, "source_job_id": origin, "attempt": 2,
            "order_id": order["order_id"], "status": "running", "device": "cpu", "delivery_options": {}}
        repository.upsert_run(run)
        (workspace / "order.json").write_text(json.dumps(parent["order"]))
        (workspace / "status.json").write_text(json.dumps(run))
        plan = plan_order_control(parent["order"], device="cpu").plan
        authority = reconstruct_control_attempt(repository, manager.jobs_dir, retry_id, plan)
        request = authority["request"]
        assert request.runtime.metadata["control_source_manifest_sha256"] == report["manifest_sha256"]
        reservation = reserve_remaining_control_budget(repository, origin, retry_id, plan,
            operation_id="retry-operation", request_sha256=hashlib.sha256(request.to_json().encode()).hexdigest())
        assert reservation["reserved_ms"] == before["binding"]["total_ms"] - before["charged_ms"]
        monkeypatch.setattr(dispatch, "execute_qualified_cnn_control", execute_qualified_cnn_control)
        registry, qualifications = config.sources()
        result = dispatch.execute_controlled_cnn_request(repository, reservation, request, plan, registry, qualifications)
        assert result.outputs["summary"]["resumed_from_epoch"] == 2
        assert result.outputs["summary"]["resume_source_job_id"] == origin
        onnx.checker.check_model(onnx.load(result.artifacts["model"]))
        card = json.loads(Path(result.artifacts["base_card"]).read_text(encoding="utf-8"))
        assert len(card["training"]["history"]) == 3
        after = repository.get_run(origin)[FIELD]
        assert after["active"] is None and after["operations"]["retry-operation"]["state"] == "settled"
        assert after["charged_ms"] == before["charged_ms"] + after["operations"]["retry-operation"]["charged_ms"]
        assert source_files == {str(p): p.read_bytes() for p in (manager.jobs_dir / origin / "checkpoints/in_progress").iterdir()}
        with pytest.raises(NodeExecutionError, match="already consumed"):
            dispatch.execute_controlled_cnn_request(repository, reservation, request, plan, registry, qualifications)
        assert repository.get_run(origin)[FIELD] == after
        assert repository.get_run(retry_id)["status"] == "running"  # no Manager terminal-state claim
        # Simulate an outer delivery/final-state failure after node completion.
        run["status"] = "failed"
        repository.upsert_run(run)
        (workspace / "status.json").write_text(json.dumps(run))
        guard = prepare_control_retry_admission(repository, retry_id, config)
        assert guard["recovery_mode"] == "delivery_only" and guard["dispatch_authorized"] is False
        assert [item["run"]["job_id"] for item in guard["records"]] == [retry_id, origin]
        assert guard["numerical"]["completed_epoch"] == 3
        # A numerically valid preview is not a permanent permit: pin actual bytes.
        checkpoint_root = workspace / "checkpoints/in_progress"
        pointer = next(checkpoint_root.glob("*-resume.json"))
        pointer_bytes = pointer.read_bytes()
        pointer.write_bytes(pointer_bytes + b" ")
        with pytest.raises(ValueError):
            guard["recheck"]()
        pointer.write_bytes(pointer_bytes)
        checkpoint = checkpoint_root / json.loads(pointer_bytes)["checkpoint_file"]
        checkpoint_bytes = checkpoint.read_bytes()
        checkpoint.write_bytes(checkpoint_bytes[:-1] + bytes([checkpoint_bytes[-1] ^ 1]))
        with pytest.raises(ValueError):
            guard["recheck"]()
        checkpoint.write_bytes(checkpoint_bytes)
        qualification_path = Path(config.qualifications_path)
        qualification_bytes = qualification_path.read_bytes()
        revoked = json.loads(qualification_bytes)
        revoked["policies"][0]["status"] = "revoked"
        qualification_path.write_text(json.dumps(revoked))
        with pytest.raises(ValueError):
            guard["recheck"]()
        qualification_path.write_bytes(qualification_bytes)
        guard["recheck"]()
        pending = {**run, "job_id": "next-retry", "source_job_id": retry_id, "attempt": 3,
            "status": "pending", "retry_reason": "", "retry_idempotency_key": "",
            "retry_request_fingerprint": hashlib.sha256(json.dumps({"source_job_id": retry_id, "reason": ""},
                sort_keys=True, separators=(",", ":")).encode()).hexdigest()}
        registered, replayed = repository.reserve_retry(source=guard["records"][0], initial_run=pending,
            authority_observations=tuple(guard["records"][1:]), control_recovery=guard)
        assert not replayed and registered["status"] == "pending"
        assert repository.get_run(origin)[FIELD] == after
        queued = inspect_registered_control_retry(repository, pending["job_id"], config)
        assert queued["recovery_mode"] == "delivery_only" and queued["dispatch_authorized"] is False
        queued["recheck"]()
        repository.upsert_run({**registered, "status": "canceled"})
        with pytest.raises(ValueError, match="changed before reservation"):
            queued["recheck"]()
        with pytest.raises(ValueError, match="missing or inactive"):
            inspect_registered_control_retry(repository, pending["job_id"], config)
        # Internal stage now consumes the registered claim and rechecks it before
        # atomic remaining-budget reservation. No Manager/HTTP retry claim here.
        running = {**registered, "status": "running"}
        repository.upsert_run(running)
        next_workspace = manager.jobs_dir / running["job_id"]
        next_workspace.mkdir()
        (next_workspace / "status.json").write_text(json.dumps(running))
        (next_workspace / "order.json").write_text(json.dumps(parent["order"]))
        context = JobContext(running["job_id"], "cpu", next_workspace, next_workspace / "events.jsonl",
            next_workspace / "card.json", extra={"order_repository": repository,
                "production_order": parent["order"], "model_graph": parent["order"]["recipe_snapshot"],
                "stage_manifests": StageManifestStore(next_workspace / "stages")})
        monkeypatch.setattr(dispatch, "execute_qualified_cnn_control", _require_delivery_without_optimizer_step)
        delivered = dispatch.execute_controlled_cnn_stage(context, config)
        assert delivered.outputs["summary"]["resumed_from_epoch"] == 3
        onnx.checker.check_model(onnx.load(delivered.artifacts["model"]))
        final_ledger = repository.get_run(origin)[FIELD]
        assert final_ledger["active"] is None and len(final_ledger["operations"]) == 3
        assert final_ledger["charged_ms"] >= after["charged_ms"]
        assert context.extra["stage_manifests"].list()[0]["status"] == "succeeded"
        with pytest.raises(ValueError):
            dispatch.execute_controlled_cnn_stage(context, config)
        assert repository.get_run(origin)[FIELD] == final_ledger
        changed = repository.get_run(origin)
        changed["error"] = "source changed after preview"
        repository.upsert_run(changed)
        with pytest.raises(AuthorityChangedError):
            repository.reserve_retry(source=guard["records"][0], initial_run={**pending, "job_id": "must-not-register"},
                authority_observations=tuple(guard["records"][1:]), control_recovery=guard)
        assert repository.get_run("must-not-register") is None
        with pytest.raises(ValueError):
            guard["recheck"]()
    finally:
        manager.shutdown(wait=True)
