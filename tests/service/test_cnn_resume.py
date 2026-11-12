"""Complete CNN epochs recover current/best weights without training contamination."""

from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources
from dsnnml.training.resume_checkpoint import RunCheckpointStore


def _data(path):
    rng = np.random.default_rng(31)
    arrays = {}
    for split, count in (("train", 9), ("validation", 5), ("test", 5)):
        grids = rng.normal(size=(count, 2, 3, 4)).astype(np.float32)
        grids = grids * np.array([2, 20], dtype=np.float32)[None, :, None, None]
        grids += np.array([10, 200], dtype=np.float32)[None, :, None, None]
        arrays[f"{split}_grids"] = grids
        arrays[f"{split}_targets"] = grids.mean(axis=(2, 3))
    np.savez_compressed(path, **arrays)
    return path


def _context(workspace, data, *, source="", parameters=None, device="cpu", fingerprint="c" * 64):
    workspace.mkdir(parents=True, exist_ok=True)
    return NodeExecutionContext(
        component="CNNFieldEncoder", node_id="cnn", stage_id="train",
        execution_fingerprint=fingerprint,
        inputs={"training_data": ArtifactRef.from_local_file("grids", data, format="npz")},
        payload={"parameters": {
            "input_variables": ["temperature", "pressure"],
            "output_variables": ["mean_temperature", "mean_pressure"],
            "grid_height": 3, "grid_width": 4, "channels": [4, 8],
            "epochs": 3, "batch_size": 4, "seed": 17, "lr": 0.003,
            **(parameters or {}),
        }},
        runtime=NodeRuntimeResources.from_local_workspace(
            workspace.name, workspace, device=device,
            metadata={"resume_source_run_id": source} if source else {},
        ),
    )


class _Interrupt(CancellationToken):
    def __init__(self, point="cnn_train_batch", occurrence=5):
        super().__init__()
        self.point, self.occurrence, self.count = point, occurrence, 0

    def raise_if_requested(self, safe_point=""):
        if safe_point == self.point:
            self.count += 1
            if self.count == self.occurrence:
                self.request("interrupt CNN for complete epoch recovery")
        super().raise_if_requested(safe_point)


def _store(context):
    return RunCheckpointStore(
        context.runtime.local_workspace() / "checkpoints" / "in_progress",
        component=context.component, node_id=context.node_id,
        execution_fingerprint=context.execution_fingerprint,
    )


def _interrupted(context, *, point="cnn_train_batch", occurrence=5):
    context.cancellation_token = _Interrupt(point, occurrence)
    with pytest.raises(CancellationRequested):
        execute_cnn_field(context)
    store = _store(context)
    payload, status = store.load(store.root)
    assert status == "restored"
    assert payload is not None
    assert not (context.runtime.local_workspace() / "card.json").exists()
    return payload


def _card(result):
    return json.loads(Path(result.artifacts["base_card"]).read_text(encoding="utf-8"))


def _same_training(expected, actual):
    before = torch.load(expected.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    after = torch.load(actual.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    assert before["best_epoch"] == after["best_epoch"]
    assert before["best_val_loss"] == after["best_val_loss"]
    for name, value in before["state_dict"].items():
        assert torch.equal(value, after["state_dict"][name]), name
    for name in ("input_mean", "input_scale", "output_mean", "output_scale"):
        assert torch.equal(before[name], after[name]), name
    assert _card(expected)["training"]["history"] == _card(actual)["training"]["history"]
    assert expected.metrics == actual.metrics
    assert Path(expected.artifacts["model"]).read_bytes() == Path(actual.artifacts["model"]).read_bytes()


def _reject_without_updates(context, monkeypatch):
    source = context.runtime.sibling_workspace(context.runtime.metadata["resume_source_run_id"])
    def files():
        return {str(p.relative_to(source)): hashlib.sha256(p.read_bytes()).hexdigest()
                for p in source.rglob("*") if p.is_file()}
    before = files()
    def forbidden(*args, **kwargs):
        pytest.fail("invalid explicit CNN retry attempted an optimizer update")
    with monkeypatch.context() as patch:
        patch.setattr(torch.optim.Adam, "step", forbidden)
        with pytest.raises(ValueError, match="checkpoint"):
            execute_cnn_field(context)
    assert files() == before


@pytest.mark.parametrize("source_mode", ["same_run", "explicit", "global"])
def test_cnn_completed_epoch_resume_matches_uninterrupted_fit(tmp_path, source_mode):
    data = _data(tmp_path / "grids.npz")
    expected = execute_cnn_field(_context(tmp_path / "complete", data))
    source = _context(tmp_path / "interrupted", data)
    payload = _interrupted(source)
    assert payload["completed_epoch"] == 1
    assert len(payload["history"]) == 1
    assert payload["best_epoch"] == 1
    assert payload["cuda_rng_state"] is None
    for name in ("torch_rng_state", "data_loader_generator_state", "input_mean"):
        assert payload[name].device.type == "cpu"
    for state in payload["optimizer_state_dict"]["state"].values():
        assert all(value.device.type == "cpu" for value in state.values())
    target = _context(
        tmp_path / ("interrupted" if source_mode == "same_run" else "resumed"), data,
        source="interrupted" if source_mode == "explicit" else "",
    )
    before = torch.get_rng_state().clone()
    result = execute_cnn_field(target)
    assert torch.equal(before, torch.get_rng_state())
    summary = result.outputs["summary"]
    assert summary["resumed_from_epoch"] == 1
    assert summary["resume_status"] == "restored"
    assert summary["resume_source_job_id"] == "interrupted"
    assert summary["resume_supported"] is True
    assert summary["resume_granularity"] == "completed_epoch"
    assert _card(result)["training"]["resumed_from_epoch"] == 1
    _same_training(expected, result)
    assert not _store(target).manifest_path.exists()
    events = [json.loads(line) for line in (
        target.runtime.local_workspace() / "events.jsonl"
    ).read_text(encoding="utf-8").splitlines()]
    starts = [event for event in events if event["event"] == "run_start"]
    assert len(starts) == (2 if source_mode == "same_run" else 1)
    assert starts[-1]["resumed_from_epoch"] == 1


def test_cnn_keeps_prior_best_validation_model_separate_from_latest_epoch(tmp_path, monkeypatch):
    data = _data(tmp_path / "grids.npz")
    original_loss = torch.nn.functional.mse_loss
    validation_calls = [0]

    def controlled_validation(prediction, target, *args, **kwargs):
        if torch.is_grad_enabled():
            return original_loss(prediction, target, *args, **kwargs)
        epoch_loss = 1 + validation_calls[0] // 2
        validation_calls[0] += 1
        return torch.tensor(float(epoch_loss), device=prediction.device)

    monkeypatch.setattr(torch.nn.functional, "mse_loss", controlled_validation)
    expected = execute_cnn_field(_context(tmp_path / "complete", data))
    validation_calls[0] = 0
    source = _context(tmp_path / "interrupted", data)
    payload = _interrupted(source, point="cnn_epoch_complete", occurrence=2)
    assert payload["completed_epoch"] == 2
    assert payload["best_epoch"] == 1
    assert any(not torch.equal(value, payload["best_state_dict"][name])
               for name, value in payload["model_state_dict"].items())
    result = execute_cnn_field(_context(tmp_path / "resumed", data, source="interrupted"))
    assert result.outputs["summary"]["resumed_from_epoch"] == 2
    assert result.outputs["summary"]["best_epoch"] == 1
    _same_training(expected, result)


@pytest.mark.parametrize("point", ["cnn_before_export", "cnn_after_export", "cnn_test_batch", "cnn_publish"])
def test_cnn_final_epoch_retries_delivery_without_training(tmp_path, point):
    data = _data(tmp_path / "grids.npz")
    expected = execute_cnn_field(_context(tmp_path / "complete", data))
    source = _context(tmp_path / "interrupted", data)
    assert _interrupted(source, point=point, occurrence=1)["completed_epoch"] == 3
    target = _context(tmp_path / "resumed", data, source="interrupted")
    target.cancellation_token = _Interrupt("cnn_train_batch", 1)
    result = execute_cnn_field(target)
    assert result.outputs["summary"]["resumed_from_epoch"] == 3
    _same_training(expected, result)


def test_cnn_retry_owns_final_epoch_if_its_second_export_fails(tmp_path, monkeypatch):
    data = _data(tmp_path / "grids.npz")
    source = _context(tmp_path / "interrupted", data)
    _interrupted(source, point="cnn_before_export", occurrence=1)
    target = _context(tmp_path / "resumed", data, source="interrupted")
    original_export = torch.onnx.export

    def fail_export(*args, **kwargs):
        raise OSError("export storage unavailable")

    monkeypatch.setattr(torch.onnx, "export", fail_export)
    with pytest.raises(OSError, match="export storage"):
        execute_cnn_field(target)
    own_store = _store(target)
    assert own_store.load(own_store.root)[0]["completed_epoch"] == 3
    _store(source).clear()
    monkeypatch.setattr(torch.onnx, "export", original_export)
    same_run = _context(tmp_path / "resumed", data)
    same_run.cancellation_token = _Interrupt("cnn_train_batch", 1)
    result = execute_cnn_field(same_run)
    assert result.outputs["summary"]["resume_source_job_id"] == "resumed"
    assert result.outputs["summary"]["resumed_from_epoch"] == 3


@pytest.mark.parametrize("change", ["parameters", "dataset", "execution_identity"])
def test_cnn_incompatible_training_identity_never_reuses_epochs(tmp_path, monkeypatch, change):
    data = _data(tmp_path / "grids.npz")
    source = _context(tmp_path / "interrupted", data)
    _interrupted(source)
    parameters = {"lr": 0.002} if change == "parameters" else {}
    fingerprint = "d" * 64 if change == "execution_identity" else "c" * 64
    if change == "dataset":
        with np.load(data) as bundle:
            arrays = {name: bundle[name] for name in bundle.files}
        arrays["train_grids"][0, 0, 0, 0] += 3
        np.savez_compressed(data, **arrays)
    _reject_without_updates(_context(
        tmp_path / "resumed", data, source="interrupted", parameters=parameters,
        fingerprint=fingerprint,
    ), monkeypatch)


def _damage(payload, fault):
    if fault == "legacy_training_contract":
        payload["training_contract"] = "cnn-grid-epoch-v1"
    elif fault == "missing_best":
        del payload["best_state_dict"]
    elif fault == "unknown_field":
        payload["unexpected"] = "not part of epoch contract"
    elif fault == "history":
        payload["history"] = []
    elif fault == "boolean_epoch":
        payload["history"][0]["epoch"] = True
    elif fault == "best_epoch":
        payload["best_epoch"] = 2
    elif fault == "best_loss":
        payload["best_val_loss"] += 1
    elif fault == "normalization":
        payload["input_mean"][0] += 1
    elif fault == "total_epochs":
        payload["total_epochs"] = True
    elif fault == "parameters":
        payload["parameters"]["seed"] += 1
    elif fault in {"torch_rng_state", "data_loader_generator_state"}:
        payload[fault] = torch.zeros(3, dtype=torch.uint8)
    elif fault == "cuda_rng_state":
        payload[fault] = torch.zeros(3, dtype=torch.uint8)
    elif fault == "best_tensor":
        next(iter(payload["best_state_dict"].values())).fill_(float("nan"))
    elif fault == "best_differs_final":
        next(iter(payload["best_state_dict"].values())).add_(1)
    elif fault == "model_tensor":
        next(iter(payload["model_state_dict"].values())).fill_(float("inf"))
    elif fault == "batch_norm_steps":
        for name, value in payload["model_state_dict"].items():
            if name.endswith("num_batches_tracked"):
                value.add_(1)
    elif fault == "batch_norm_variance":
        for name, value in payload["model_state_dict"].items():
            if name.endswith("running_var"):
                value.fill_(-1)
    elif fault == "optimizer_groups":
        payload["optimizer_state_dict"]["param_groups"][0]["lr"] *= 2
    elif fault == "optimizer_missing":
        payload["optimizer_state_dict"]["state"] = {}
    elif fault == "optimizer_step":
        next(iter(payload["optimizer_state_dict"]["state"].values()))["step"].add_(1)
    elif fault == "optimizer_shape":
        next(iter(payload["optimizer_state_dict"]["state"].values()))["exp_avg"] = torch.zeros(1)
    elif fault == "optimizer_variance":
        next(iter(payload["optimizer_state_dict"]["state"].values()))["exp_avg_sq"].fill_(-1)
    elif fault == "optimizer_extra":
        next(iter(payload["optimizer_state_dict"]["state"].values()))["extra"] = 1
    else:
        raise AssertionError(fault)


@pytest.mark.parametrize("fault", [
    "legacy_training_contract",
    "missing_best", "unknown_field", "history", "boolean_epoch", "best_epoch", "best_loss",
    "normalization", "total_epochs", "parameters", "torch_rng_state",
    "data_loader_generator_state", "cuda_rng_state", "best_tensor", "best_differs_final",
    "model_tensor", "batch_norm_steps", "batch_norm_variance", "optimizer_groups",
    "optimizer_missing", "optimizer_step", "optimizer_shape", "optimizer_variance", "optimizer_extra",
])
@pytest.mark.parametrize("explicit", [True, False])
def test_cnn_invalid_checkpoint_respects_explicit_retry_policy(tmp_path, monkeypatch, fault, explicit):
    data = _data(tmp_path / "grids.npz")
    expected = execute_cnn_field(_context(tmp_path / "complete", data))
    source = _context(tmp_path / "interrupted", data)
    payload = _interrupted(source)
    _damage(payload, fault)
    _store(source).save(payload, completed_epoch=1)
    if explicit:
        _reject_without_updates(_context(tmp_path / "resumed", data, source="interrupted"), monkeypatch)
        return
    # No explicit source: retain the existing local recovery/fallback policy.
    result = execute_cnn_field(_context(tmp_path / "interrupted", data))
    assert result.outputs["summary"]["resumed_from_epoch"] == 0
    assert result.outputs["summary"]["resume_status"] == "checkpoint_state_invalid"
    _same_training(expected, result)


@pytest.mark.parametrize("explicit", [True, False])
def test_cnn_partial_restore_exception_respects_retry_policy(tmp_path, monkeypatch, explicit):
    data = _data(tmp_path / "grids.npz")
    expected = execute_cnn_field(_context(tmp_path / "complete", data))
    source = _context(tmp_path / "interrupted", data)
    _interrupted(source)
    original_load = torch.optim.Adam.load_state_dict

    def fail_after_optimizer_state(self, state):
        original_load(self, state)
        torch.rand(10)
        raise RuntimeError("late state restore failure")

    monkeypatch.setattr(torch.optim.Adam, "load_state_dict", fail_after_optimizer_state)
    if explicit:
        _reject_without_updates(_context(tmp_path / "resumed", data, source="interrupted"), monkeypatch)
        return
    result = execute_cnn_field(_context(tmp_path / "interrupted", data))
    assert result.outputs["summary"]["resume_status"] == "checkpoint_state_invalid"
    _same_training(expected, result)


@pytest.mark.parametrize("device_type,device_index", [("cuda", 0), ("cpu", 0)])
@pytest.mark.parametrize("explicit", [True, False])
def test_cnn_device_mismatch_respects_retry_policy(tmp_path, monkeypatch, device_type, device_index, explicit):
    data = _data(tmp_path / "grids.npz")
    expected = execute_cnn_field(_context(tmp_path / "complete", data))
    source = _context(tmp_path / "interrupted", data)
    payload = _interrupted(source)
    payload["training_device_type"] = device_type
    payload["training_device_index"] = device_index
    _store(source).save(payload, completed_epoch=1)
    if explicit:
        _reject_without_updates(_context(tmp_path / "resumed", data, source="interrupted"), monkeypatch)
        return
    result = execute_cnn_field(_context(tmp_path / "interrupted", data))
    assert result.outputs["summary"]["resume_status"] == "checkpoint_device_mismatch"
    assert result.outputs["summary"]["resumed_from_epoch"] == 0
    _same_training(expected, result)


@pytest.mark.parametrize("damage", ["digest", "unpicklable"])
@pytest.mark.parametrize("explicit", [True, False])
def test_cnn_corrupt_checkpoint_respects_retry_policy(tmp_path, monkeypatch, damage, explicit):
    data = _data(tmp_path / "grids.npz")
    source = _context(tmp_path / "interrupted", data)
    _interrupted(source)
    store = _store(source)
    manifest = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    path = store.root / manifest["checkpoint_file"]
    path.write_bytes(b"not a pytorch checkpoint")
    if damage == "unpicklable":
        manifest["size_bytes"] = path.stat().st_size
        manifest["sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        store.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    if explicit:
        _reject_without_updates(_context(tmp_path / "resumed", data, source="interrupted"), monkeypatch)
        return
    result = execute_cnn_field(_context(tmp_path / "interrupted", data))
    assert result.outputs["summary"]["resumed_from_epoch"] == 0
    assert result.outputs["summary"]["resume_status"] in {
        "checkpoint_size_mismatch", "checkpoint_load_failed",
    }


def test_cnn_epoch_pointer_failure_keeps_previous_complete_epoch(tmp_path, monkeypatch):
    data = _data(tmp_path / "grids.npz")
    source = _context(tmp_path / "interrupted", data)
    _interrupted(source, point="cnn_epoch_complete", occurrence=1)
    target = _context(tmp_path / "interrupted", data)
    original_replace = os.replace
    manifest_writes = [0]

    def fail_second_pointer(source, destination):
        if str(destination).endswith("-resume.json"):
            manifest_writes[0] += 1
            # The first write establishes retry ownership of restored epoch 1.
            if manifest_writes[0] == 2:
                raise OSError("atomic epoch pointer unavailable")
        return original_replace(source, destination)

    monkeypatch.setattr(os, "replace", fail_second_pointer)
    with pytest.raises(OSError, match="epoch pointer"):
        execute_cnn_field(target)
    store = _store(target)
    payload, status = store.load(store.root)
    assert status == "restored"
    assert payload["completed_epoch"] == 1


@pytest.mark.parametrize("deferred", [True, False])
def test_cnn_success_respects_outer_run_checkpoint_ownership(tmp_path, deferred):
    data = _data(tmp_path / "grids.npz")
    context = _context(tmp_path / "run", data)
    context.runtime.metadata["defer_cnn_checkpoint_cleanup"] = deferred
    result = execute_cnn_field(context)
    assert _store(context).manifest_path.exists() is deferred
    assert Path(result.artifacts["model"]).is_file()
    snapshot = torch.load(result.artifacts["checkpoint"], weights_only=True)
    assert snapshot["kind"] == "inference_snapshot"
    assert snapshot["resume_supported"] is False


def test_cnn_checkpoint_cleanup_failure_never_invalidates_delivery(tmp_path, monkeypatch, caplog):
    data = _data(tmp_path / "grids.npz")
    context = _context(tmp_path / "run", data)

    def failed_cleanup(self):
        raise OSError("checkpoint locked")

    monkeypatch.setattr(RunCheckpointStore, "clear", failed_cleanup)
    result = execute_cnn_field(context)
    assert Path(result.artifacts["model"]).is_file()
    assert "checkpoint cleanup failed" in caplog.text
    assert _store(context).manifest_path.exists()


def test_cnn_resume_source_cannot_escape_run_root(tmp_path):
    data = _data(tmp_path / "grids.npz")
    context = _context(tmp_path / "run", data, source="../outside")
    with pytest.raises(ValueError, match="sibling run_id"):
        execute_cnn_field(context)
    assert not (context.runtime.local_workspace() / "events.jsonl").exists()


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA hardware")
def test_cnn_cuda_resume_restores_selected_device_rng_and_adam(tmp_path):
    data = _data(tmp_path / "grids.npz")
    expected = execute_cnn_field(_context(tmp_path / "complete", data, device="cuda:0"))
    source = _context(tmp_path / "interrupted", data, device="cuda:0")
    payload = _interrupted(source)
    assert payload["training_device_type"] == "cuda"
    assert payload["training_device_index"] == 0
    assert payload["cuda_rng_state"].device.type == "cpu"
    cpu_rng, cuda_rngs = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    result = execute_cnn_field(_context(
        tmp_path / "resumed", data, source="interrupted", device="cuda:0",
    ))
    assert result.outputs["summary"]["resumed_from_epoch"] == 1
    assert torch.equal(cpu_rng, torch.get_rng_state())
    for before, after in zip(cuda_rngs, torch.cuda.get_rng_state_all()):
        assert torch.equal(before, after)
    _same_training(expected, result)
