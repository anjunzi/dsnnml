"""Standalone CNN regression must deliver the same physical prediction contract."""

from __future__ import annotations

import json
import os
import shutil
from pathlib import Path

import numpy as np
import onnx
import onnxruntime as ort
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.models.cnn_field import CNNFieldConfig, CNNFieldEncoder
from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources


def _arrays():
    generator = np.random.default_rng(27)
    arrays = {}
    for split, count in (("train", 12), ("validation", 6), ("test", 6)):
        grids = generator.normal(size=(count, 2, 3, 4)).astype(np.float32)
        grids = grids * np.asarray([2, 20], dtype=np.float32)[None, :, None, None]
        grids += np.asarray([10, 200], dtype=np.float32)[None, :, None, None]
        targets = grids.mean(axis=(2, 3)) * np.asarray([3, 0.2], dtype=np.float32)
        targets += np.asarray([50, -7], dtype=np.float32)
        arrays[f"{split}_grids"] = grids
        arrays[f"{split}_targets"] = targets
    return arrays


def _context(workspace, *, arrays=None, parameters=None, device="cpu"):
    workspace.mkdir(parents=True)
    path = workspace / "training.npz"
    np.savez_compressed(path, **(_arrays() if arrays is None else arrays))
    return NodeExecutionContext(
        component="CNNFieldEncoder", node_id="cnn", stage_id="train",
        execution_fingerprint="c" * 64,
        inputs={"training_data": ArtifactRef.from_local_file(
            "cnn-dataset", path, format="npz", metadata={"contract_id": "grid-supervised-v1"},
        )},
        payload={"parameters": {
            "input_variables": ["temperature", "pressure"],
            "output_variables": ["thrust", "flow"],
            "grid_height": 3, "grid_width": 4, "channels": [4, 8],
            "kernel_size": 3, "epochs": 2, "batch_size": 5, "lr": 0.005, "seed": 17,
            **(parameters or {}),
        }},
        runtime=NodeRuntimeResources.from_local_workspace(workspace.name, workspace, device=device),
    )


def _checkpoint_predictions(checkpoint, grids):
    model = CNNFieldEncoder(CNNFieldConfig(**checkpoint["config"]))
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    mean = checkpoint["input_mean"].reshape(1, -1, 1, 1)
    scale = checkpoint["input_scale"].reshape(1, -1, 1, 1)
    with torch.no_grad():
        normalized = (torch.from_numpy(grids) - mean) / scale
        return (
            model(normalized) * checkpoint["output_scale"] + checkpoint["output_mean"]
        ).numpy()


def test_cnn_exports_physical_flat_grid_predictions_and_train_only_normalization(tmp_path):
    from dsnnml.service.cnn_execution import execute_cnn_field

    context = _context(tmp_path / "run")
    before = torch.get_rng_state().clone()
    result = execute_cnn_field(context)
    assert torch.equal(before, torch.get_rng_state())
    checkpoint = torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    assert checkpoint["kind"] == "inference_snapshot"
    assert checkpoint["resume_supported"] is False
    arrays = _arrays()
    for name, actual in (
        ("input_mean", arrays["train_grids"].mean(axis=(0, 2, 3), dtype=np.float64)),
        ("input_scale", arrays["train_grids"].std(axis=(0, 2, 3), dtype=np.float64)),
        ("output_mean", arrays["train_targets"].mean(axis=0, dtype=np.float64)),
        ("output_scale", arrays["train_targets"].std(axis=0, dtype=np.float64)),
    ):
        np.testing.assert_allclose(checkpoint[name], actual, rtol=1e-6)
    onnx.checker.check_model(onnx.load(result.artifacts["model"]))
    session = ort.InferenceSession(result.artifacts["model"], providers=["CPUExecutionProvider"])
    assert session.get_inputs()[0].shape == ["batch", 24]
    assert session.get_outputs()[0].shape == ["batch", 2]
    for count in (1, 3, 6):
        grids = arrays["test_grids"][:count]
        actual = session.run(None, {"grids": grids.reshape(count, -1)})[0]
        expected = _checkpoint_predictions(checkpoint, grids)
        np.testing.assert_allclose(actual, expected, rtol=1e-4, atol=1e-5)
    card = json.loads(Path(result.artifacts["base_card"]).read_text(encoding="utf-8"))
    assert card["architecture"] == "CNNFieldEncoder"
    assert card["extra"]["delivery_type"] == "grid_regression_model"
    assert card["extra"]["input_shape"] == [None, 2, 3, 4]
    assert card["extra"]["flatten_order"] == "NCHW_C_order"
    assert card["training"]["resume_supported"] is True
    assert card["training"]["resume_granularity"] == "completed_epoch"
    assert card["training"]["split_sizes"] == {"train": 12, "validation": 6, "test": 6}
    assert card["evaluation"]["source"] == "test_grids_only"
    assert card["evaluation"]["runtime"] == "onnxruntime_cpu"
    assert set(card["evaluation"]["per_variable"]) == {"thrust", "flow"}
    assert result.output_artifacts["predictions"].format == "onnx"
    assert result.outputs["summary"]["sample_count"] == 6
    assert (context.runtime.local_workspace() / "card.json").is_file()


def test_holdout_changes_cannot_select_weights_or_fit_normalization(tmp_path):
    from dsnnml.service.cnn_execution import execute_cnn_field

    first = execute_cnn_field(_context(tmp_path / "first"))
    arrays = _arrays()
    arrays["test_grids"] += 100
    arrays["test_targets"] *= 3
    second = execute_cnn_field(_context(tmp_path / "second", arrays=arrays))
    before = torch.load(first.artifacts["checkpoint"], weights_only=True)
    after = torch.load(second.artifacts["checkpoint"], weights_only=True)
    assert before["best_epoch"] == after["best_epoch"]
    for name, value in before["state_dict"].items():
        assert torch.equal(value, after["state_dict"][name]), name
    for name in ("input_mean", "input_scale", "output_mean", "output_scale"):
        assert torch.equal(before[name], after[name])
    assert first.metrics != second.metrics


def test_validation_only_selects_best_epoch_and_never_fits_normalization(tmp_path):
    from dsnnml.service.cnn_execution import execute_cnn_field

    arrays = _arrays()
    arrays["validation_grids"] += 200
    arrays["validation_targets"] -= 100
    result = execute_cnn_field(_context(tmp_path / "run", arrays=arrays))
    checkpoint = torch.load(result.artifacts["checkpoint"], weights_only=True)
    card = json.loads(Path(result.artifacts["base_card"]).read_text(encoding="utf-8"))
    history = card["training"]["history"]
    best = min(history, key=lambda item: item["val_loss"])
    assert checkpoint["best_epoch"] == card["training"]["best_epoch"] == best["epoch"]
    expected = _checkpoint_predictions(checkpoint, arrays["validation_grids"])
    normalized_error = (expected - arrays["validation_targets"]) / checkpoint["output_scale"].numpy()
    full_loss = float(np.mean(normalized_error**2))
    assert checkpoint["best_val_loss"] == pytest.approx(full_loss, rel=1e-5)
    np.testing.assert_allclose(
        checkpoint["input_mean"], arrays["train_grids"].mean(axis=(0, 2, 3)), rtol=1e-6,
    )
    np.testing.assert_allclose(checkpoint["output_mean"], arrays["train_targets"].mean(axis=0), rtol=1e-6)


def test_metrics_use_delivered_physical_predictions_and_dataset_version(tmp_path):
    from dsnnml.service.cnn_execution import execute_cnn_field

    context = _context(tmp_path / "run")
    context.inputs["training_data"].metadata["dataset_version"] = "external-cnn-v7"
    result = execute_cnn_field(context)
    session = ort.InferenceSession(result.artifacts["model"], providers=["CPUExecutionProvider"])
    arrays = _arrays()
    predicted = session.run(None, {"grids": arrays["test_grids"].reshape(6, -1)})[0]
    target = arrays["test_targets"]
    predicted, target = predicted.astype(np.float64), target.astype(np.float64)
    error = predicted - target
    expected = {
        "r2": float(np.mean(1 - np.sum(error**2, axis=0) / (
            np.sum((target - target.mean(axis=0))**2, axis=0)
        ))),
        "rmse": float(np.mean(np.sqrt(np.mean(error**2, axis=0)))),
        "mae": float(np.mean(np.abs(error))),
        "mape": float(np.mean(np.abs(error) / np.where(target == 0, 1e-8, np.abs(target)))),
        "max_error": float(np.max(np.abs(error))),
        "relative_l2": float(np.linalg.norm(error.astype(np.float64))
                             / np.linalg.norm(target.astype(np.float64))),
    }
    for name, value in expected.items():
        assert result.metrics[name] == pytest.approx(value, rel=1e-5, abs=1e-6)
    card = json.loads(Path(result.artifacts["base_card"]).read_text(encoding="utf-8"))
    from dsnnml.training.evaluation_contract import internal_metric_summary

    assert internal_metric_summary(card["evaluation"]) == result.metrics
    assert "rmse" not in card["evaluation"]["summary"]
    assert card["evaluation"]["diagnostics"]["acceptance_eligible"] is False
    assert card["evaluation"]["dataset_version"] == "external-cnn-v7"
    assert result.outputs["summary"]["dataset_version"] == "external-cnn-v7"
    assert card["evaluation"]["sample_count"] == 6


def test_constant_train_channel_and_target_use_unit_scale(tmp_path):
    from dsnnml.service.cnn_execution import execute_cnn_field

    arrays = _arrays()
    arrays["train_grids"][:, 1] = 300
    arrays["train_targets"][:, 1] = 20
    result = execute_cnn_field(_context(tmp_path / "run", arrays=arrays))
    checkpoint = torch.load(result.artifacts["checkpoint"], weights_only=True)
    assert checkpoint["input_scale"][1] == 1
    assert checkpoint["output_scale"][1] == 1
    assert all(np.isfinite(value) for value in result.metrics.values())


@pytest.mark.parametrize("parameters, message", [
    ({"unknown": 1}, "unknown"), ({"epochs": True}, "epochs"),
    ({"epochs": 0}, "epochs"), ({"batch_size": 0}, "batch_size"),
    ({"lr": "0.01"}, "lr"), ({"lr": True}, "lr"),
    ({"lr": float("nan")}, "lr"), ({"lr": -1}, "lr"),
    ({"channels": []}, "channels"), ({"channels": [4, 0]}, "channels"),
    ({"channels": [True]}, "channels"), ({"channels": 4}, "channels"),
    ({"kernel_size": 2}, "kernel_size"), ({"kernel_size": 0}, "kernel_size"),
    ({"kernel_size": 3.0}, "kernel_size"), ({"seed": -1}, "seed"),
    ({"seed": 2**32}, "seed"), ({"input_variables": []}, "input_variables"),
    ({"input_variables": ["a", " a "]}, "input_variables"),
    ({"output_variables": ["only-one"]}, "output_variables"),
    ({"grid_height": 1}, "grid_height"), ({"grid_width": 5}, "grid_width"),
])
def test_invalid_recipe_parameters_fail_before_training(tmp_path, parameters, message):
    from dsnnml.service.cnn_execution import execute_cnn_field

    context = _context(tmp_path / "run", parameters=parameters)
    with pytest.raises(ValueError, match=message):
        execute_cnn_field(context)
    assert not (context.runtime.local_workspace() / "events.jsonl").exists()


class _CancelAt(CancellationToken):
    def __init__(self, point):
        super().__init__()
        self.point = point

    def raise_if_requested(self, safe_point=""):
        if safe_point == self.point:
            self.request("stop CNN safely")
        super().raise_if_requested(safe_point)


@pytest.mark.parametrize("point", [
    "cnn_before_read", "cnn_after_read", "cnn_before_training", "cnn_train_batch",
    "cnn_after_train_batch", "cnn_validation_batch", "cnn_epoch_complete",
    "cnn_before_export", "cnn_after_export", "cnn_test_batch", "cnn_test_metrics_batch", "cnn_before_publish",
    "cnn_publish", "cnn_after_publish",
])
def test_cancellation_never_overwrites_existing_model_or_card(tmp_path, point):
    from dsnnml.service.cnn_execution import execute_cnn_field

    context = _context(tmp_path / "run")
    workspace = context.runtime.local_workspace()
    model = workspace / "onnx" / "blackbox_step.onnx"
    model.parent.mkdir()
    model.write_bytes(b"previous model")
    card = workspace / "card.json"
    card.write_bytes(b"previous card")
    context.cancellation_token = _CancelAt(point)
    with pytest.raises(CancellationRequested, match=point):
        execute_cnn_field(context)
    assert model.read_bytes() == b"previous model"
    assert card.read_bytes() == b"previous card"
    assert not list(workspace.glob(".cnn-delivery-*"))


def test_storage_failure_rolls_back_the_entire_existing_delivery(tmp_path, monkeypatch):
    from dsnnml.service.cnn_execution import execute_cnn_field

    context = _context(tmp_path / "run")
    workspace = context.runtime.local_workspace()
    previous = {}
    for relative in (
        "onnx/blackbox_step.onnx", "cnn/cnn_field.pt", "cnn/report.json", "cnn/card.json", "card.json",
    ):
        path = workspace / relative
        path.parent.mkdir(parents=True, exist_ok=True)
        previous[path] = ("previous " + relative).encode()
        path.write_bytes(previous[path])
    original = os.replace

    def fail_new_onnx(source, destination, *args, **kwargs):
        if Path(source).name == "model.onnx":
            raise OSError("simulated final ONNX storage failure")
        return original(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "replace", fail_new_onnx)
    with pytest.raises(OSError, match="final ONNX storage failure"):
        execute_cnn_field(context)
    for path, content in previous.items():
        assert path.read_bytes() == content
    assert not list(workspace.glob(".cnn-delivery-*"))


def test_onnx_export_failure_removes_partial_file_without_publishing(tmp_path, monkeypatch):
    from dsnnml.service.cnn_execution import execute_cnn_field

    context = _context(tmp_path / "run")

    def failed_export(model, inputs, destination, **kwargs):
        Path(destination).write_bytes(b"partial ONNX")
        raise RuntimeError("export failed")

    monkeypatch.setattr(torch.onnx, "export", failed_export)
    with pytest.raises(RuntimeError, match="export failed"):
        execute_cnn_field(context)
    workspace = context.runtime.local_workspace()
    assert not (workspace / "card.json").exists()
    assert not (workspace / "onnx" / "blackbox_step.onnx").exists()
    assert not list(workspace.glob(".cnn-delivery-*"))


@pytest.mark.skipif(not torch.cuda.is_available(), reason="CUDA device unavailable")
def test_cuda_training_exports_cpu_onnx_and_restores_rng_states(tmp_path):
    from dsnnml.service.cnn_execution import execute_cnn_field

    context = _context(tmp_path / "run", device="cuda:0")
    cpu_state, cuda_states = torch.get_rng_state(), torch.cuda.get_rng_state_all()
    result = execute_cnn_field(context)
    assert torch.equal(cpu_state, torch.get_rng_state())
    for expected, actual in zip(cuda_states, torch.cuda.get_rng_state_all()):
        assert torch.equal(expected, actual)
    card = json.loads(Path(result.artifacts["base_card"]).read_text(encoding="utf-8"))
    assert card["training"]["device"] == "cuda:0"
    assert card["evaluation"]["runtime"] == "onnxruntime_cpu"
    checkpoint = torch.load(result.artifacts["checkpoint"], weights_only=True)
    assert all(tensor.device.type == "cpu" for tensor in checkpoint["state_dict"].values())


@pytest.mark.parametrize("overrides", [{"epochs": 1}, [], False, "unsupported"])
def test_runtime_overrides_cannot_be_silently_ignored(tmp_path, overrides):
    from dsnnml.service.cnn_execution import execute_cnn_field

    context = _context(tmp_path / "run")
    context.runtime.metadata["overrides"] = overrides
    with pytest.raises(ValueError, match="overrides"):
        execute_cnn_field(context)
    assert not (context.runtime.local_workspace() / "events.jsonl").exists()


def test_publication_never_replaces_or_deletes_an_existing_directory(tmp_path):
    from dsnnml.service.cnn_execution import execute_cnn_field

    context = _context(tmp_path / "run")
    workspace = context.runtime.local_workspace()
    invalid_target = workspace / "card.json"
    invalid_target.mkdir()
    marker = invalid_target / "must-remain.txt"
    marker.write_text("not a generated model card", encoding="utf-8")
    with pytest.raises(ValueError, match="regular file"):
        execute_cnn_field(context)
    assert marker.read_text(encoding="utf-8") == "not a generated model card"
    assert not (workspace / "onnx" / "blackbox_step.onnx").exists()


def test_failed_rollback_keeps_prior_card_in_a_documented_recovery_directory(tmp_path, monkeypatch):
    from dsnnml._paths import plain_path
    from dsnnml.service.cnn_execution import execute_cnn_field

    context = _context(tmp_path / "run")
    workspace = context.runtime.local_workspace()
    card = workspace / "card.json"
    card.write_bytes(b"irreplaceable previous card")
    original = os.replace

    def unavailable_storage(source, destination, *args, **kwargs):
        if Path(source).name == "model.onnx":
            raise OSError("new model cannot be committed")
        if Path(source).name.startswith("backup-") and plain_path(destination) == card:
            raise OSError("prior card cannot be restored yet")
        return original(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "replace", unavailable_storage)
    with pytest.raises(RuntimeError, match="recovery"):
        execute_cnn_field(context)
    recovery = next(workspace.glob(".cnn-delivery-*/recovery.json"))
    records = json.loads(recovery.read_text(encoding="utf-8"))["unrestored_files"]
    entry = next(item for item in records if Path(item["destination"]) == card)
    assert Path(entry["backup"]).read_bytes() == b"irreplaceable previous card"


def test_large_finite_physical_targets_use_float64_metric_accumulation(tmp_path):
    from dsnnml.service.cnn_execution import execute_cnn_field

    arrays = _arrays()
    for split in ("train", "validation", "test"):
        arrays[f"{split}_targets"] *= np.float32(1e20)
    result = execute_cnn_field(_context(tmp_path / "run", arrays=arrays))
    session = ort.InferenceSession(result.artifacts["model"], providers=["CPUExecutionProvider"])
    prediction = session.run(None, {"grids": arrays["test_grids"].reshape(6, -1)})[0]
    error = prediction.astype(np.float64) - arrays["test_targets"].astype(np.float64)
    expected_rmse = float(np.sqrt(np.mean(error**2, axis=0)).mean())
    assert result.metrics["rmse"] == pytest.approx(expected_rmse, rel=1e-5)
    assert all(np.isfinite(value) for value in result.metrics.values())
    card = json.loads(Path(result.artifacts["base_card"]).read_text(encoding="utf-8"))
    assert card["evaluation"]["metrics_accumulation"] == "float64"


def test_cleanup_failure_does_not_turn_a_published_delivery_into_training_failure(tmp_path, monkeypatch):
    from dsnnml.service.cnn_execution import execute_cnn_field

    context = _context(tmp_path / "run")

    def cleanup_denied(directory, *args, **kwargs):
        raise PermissionError("temporary backup is still in use")

    monkeypatch.setattr(shutil, "rmtree", cleanup_denied)
    result = execute_cnn_field(context)
    assert Path(result.artifacts["model"]).is_file()
    assert (context.runtime.local_workspace() / "card.json").is_file()


def test_cnn_evaluates_actual_onnx_predictions_in_bounded_batches(tmp_path, monkeypatch):
    from dsnnml.service.cnn_execution import execute_cnn_field
    from dsnnml.training import streaming_regression

    original = streaming_regression.RegressionAccumulator
    counts = []

    class ObservedAccumulator(original):
        def update(self, prediction, target):
            assert len(prediction) <= 5
            counts.append(len(prediction))
            super().update(prediction, target)

    monkeypatch.setattr(streaming_regression, "RegressionAccumulator", ObservedAccumulator)
    result = execute_cnn_field(_context(tmp_path / "run"))
    assert counts == [5, 1]
    assert result.metrics["rmse"] > 0


def test_metric_failure_retains_epoch_and_retry_only_repeats_delivery(tmp_path, monkeypatch):
    from dsnnml.service.cnn_execution import execute_cnn_field
    from dsnnml.training.streaming_regression import RegressionAccumulator

    context = _context(tmp_path / "run")
    workspace = context.runtime.local_workspace()
    original = RegressionAccumulator.update

    def fail(self, prediction, target):
        raise ValueError("metric accumulation unavailable")

    monkeypatch.setattr(RegressionAccumulator, "update", fail)
    with pytest.raises(ValueError, match="metric accumulation unavailable"):
        execute_cnn_field(context)
    assert not (workspace / "card.json").exists()
    assert not list(workspace.glob("cnn-data-*"))
    assert not list(workspace.glob(".cnn-delivery-*"))
    assert list((workspace / "checkpoints/in_progress").glob("*-resume.json"))
    monkeypatch.setattr(RegressionAccumulator, "update", original)
    result = execute_cnn_field(context)
    assert result.outputs["summary"]["resumed_from_epoch"] == 2
