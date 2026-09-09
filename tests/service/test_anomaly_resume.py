"""Epoch resume must reproduce uninterrupted fixed-epoch anomaly training."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.anomaly_execution import execute_transformer_anomaly
from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources
from dsnnml.training.resume_checkpoint import RunCheckpointStore


def _data(path):
    rng = np.random.default_rng(91)
    train = rng.normal(size=(12, 4, 2)).astype(np.float32)
    calibration = rng.normal(size=(6, 4, 2)).astype(np.float32)
    test = rng.normal(size=(6, 4, 2)).astype(np.float32)
    test[3:] += 8
    np.savez_compressed(
        path,
        train_windows=train,
        calibration_windows=calibration,
        test_windows=test,
        test_labels=np.asarray([0, 0, 0, 1, 1, 1], dtype=np.int64),
    )
    return path


def _context(workspace, data, *, source="", parameters=None, device="cpu"):
    workspace.mkdir(exist_ok=True)
    return NodeExecutionContext(
        component="TransformerAnomalyDetector",
        node_id="detector",
        stage_id="train",
        execution_fingerprint="same-graph-and-training-input",
        inputs={"training_data": ArtifactRef.from_local_file("windows", data, format="npz")},
        payload={
            "parameters": {
                "sensor_variables": ["temperature", "pressure"],
                "seq_len": 4,
                "d_model": 8,
                "n_heads": 2,
                "n_layers": 1,
                "ffn_dim": 16,
                "dropout": 0.25,
                "epochs": 3,
                "batch_size": 4,
                "threshold_quantile": 0.8,
                **(parameters or {}),
            }
        },
        runtime=NodeRuntimeResources.from_local_workspace(
            workspace.name,
            workspace,
            device=device,
            metadata={"resume_source_run_id": source} if source else {},
        ),
    )


class _Interrupt(CancellationToken):
    def __init__(self, point="anomaly_batch", occurrence=5):
        super().__init__()
        self.point = point
        self.occurrence = occurrence
        self.count = 0

    def raise_if_requested(self, safe_point=""):
        if safe_point == self.point:
            self.count += 1
            if self.count == self.occurrence:
                self.request("interrupt training for recovery test")
        super().raise_if_requested(safe_point)


def _store(context):
    return RunCheckpointStore(
        context.runtime.local_workspace() / "checkpoints" / "in_progress",
        component=context.component,
        node_id=context.node_id,
        execution_fingerprint=context.execution_fingerprint,
    )


def _interrupted(context, *, point="anomaly_batch", occurrence=5):
    context.cancellation_token = _Interrupt(point, occurrence)
    with pytest.raises(CancellationRequested):
        execute_transformer_anomaly(context)
    assert not (context.runtime.local_workspace() / "card.json").exists()
    store = _store(context)
    payload, status = store.load(store.root)
    assert status == "restored"
    assert payload is not None
    return payload


def _assert_same_training(first, second):
    expected = torch.load(first.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    actual = torch.load(second.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    for name, value in expected["state_dict"].items():
        assert torch.equal(value, actual["state_dict"][name]), name
    for name in ("normalization_mean", "normalization_scale"):
        assert torch.equal(expected[name], actual[name]), name
    assert expected["threshold"] == actual["threshold"]
    first_card = json.loads(Path(first.artifacts["base_card"]).read_text(encoding="utf-8"))
    second_card = json.loads(Path(second.artifacts["base_card"]).read_text(encoding="utf-8"))
    assert first_card["training"]["history"] == second_card["training"]["history"]
    assert first.metrics == second.metrics


@pytest.mark.parametrize("same_run", [False, True])
def test_resume_last_complete_epoch_matches_uninterrupted_training(tmp_path, same_run):
    data = _data(tmp_path / "windows.npz")
    complete = execute_transformer_anomaly(_context(tmp_path / "complete", data))
    source = _context(tmp_path / "interrupted", data)
    payload = _interrupted(source)
    assert payload["completed_epoch"] == 1
    assert len(payload["history"]) == 1
    assert payload["optimizer_state_dict"]["state"]
    for name in ("torch_rng_state", "data_loader_generator_state", "normalization_mean"):
        assert torch.is_tensor(payload[name])
        assert payload[name].device.type == "cpu"

    resumed_context = (
        _context(tmp_path / "interrupted", data)
        if same_run
        else _context(tmp_path / "resumed", data, source="interrupted")
    )
    resumed = execute_transformer_anomaly(resumed_context)
    summary = resumed.outputs["summary"]
    assert summary["resumed_from_epoch"] == 1
    assert summary["resume_status"] == "restored"
    assert summary["resume_source_job_id"] == "interrupted"
    _assert_same_training(complete, resumed)
    assert not _store(resumed_context).manifest_path.exists()


def test_cancel_after_final_epoch_resumes_calibration_without_retraining(tmp_path):
    data = _data(tmp_path / "windows.npz")
    complete = execute_transformer_anomaly(_context(tmp_path / "complete", data))
    source = _context(tmp_path / "interrupted", data)
    payload = _interrupted(source, point="anomaly_before_calibration", occurrence=1)
    assert payload["completed_epoch"] == 3
    target = _context(tmp_path / "resumed", data, source="interrupted")
    # Any training batch would fail this retry; calibration still completes.
    target.cancellation_token = _Interrupt("anomaly_batch", 1)
    resumed = execute_transformer_anomaly(target)
    assert resumed.outputs["summary"]["resumed_from_epoch"] == 3
    _assert_same_training(complete, resumed)


@pytest.mark.parametrize("change", ["parameters", "dataset"])
def test_mismatched_training_fingerprint_restarts_cleanly(tmp_path, change):
    data = _data(tmp_path / "windows.npz")
    source = _context(tmp_path / "interrupted", data)
    _interrupted(source)
    parameters = {"lr": 0.002} if change == "parameters" else {}
    if change == "dataset":
        with np.load(data) as bundle:
            values = {name: bundle[name] for name in bundle.files}
        values["train_windows"][0, 0, 0] += 3
        np.savez_compressed(data, **values)
    expected = execute_transformer_anomaly(
        _context(tmp_path / "fresh", data, parameters=parameters)
    )
    resumed = execute_transformer_anomaly(
        _context(tmp_path / "resumed", data, source="interrupted", parameters=parameters)
    )
    assert resumed.outputs["summary"]["resumed_from_epoch"] == 0
    assert resumed.outputs["summary"]["resume_status"] == "checkpoint_training_fingerprint_mismatch"
    _assert_same_training(expected, resumed)


def test_invalid_optimizer_or_rng_state_discards_partial_restore(tmp_path):
    data = _data(tmp_path / "windows.npz")
    expected = execute_transformer_anomaly(_context(tmp_path / "complete", data))
    source = _context(tmp_path / "interrupted", data)
    payload = _interrupted(source)
    payload["data_loader_generator_state"] = torch.ones(3, dtype=torch.uint8)
    _store(source).save(payload, completed_epoch=1)
    resumed = execute_transformer_anomaly(
        _context(tmp_path / "resumed", data, source="interrupted")
    )
    assert resumed.outputs["summary"]["resumed_from_epoch"] == 0
    assert resumed.outputs["summary"]["resume_status"] == "checkpoint_state_invalid"
    _assert_same_training(expected, resumed)


def test_resume_source_cannot_escape_the_run_directory(tmp_path):
    data = _data(tmp_path / "windows.npz")
    context = _context(tmp_path / "run", data, source="../outside")
    with pytest.raises(ValueError, match="sibling run_id"):
        execute_transformer_anomaly(context)
    assert not (context.runtime.local_workspace() / "events.jsonl").exists()


@pytest.mark.parametrize("device_type,device_index", [("cuda", 0), ("cpu", 1)])
def test_resume_restarts_when_training_device_identity_differs(tmp_path, device_type, device_index):
    data = _data(tmp_path / "windows.npz")
    expected = execute_transformer_anomaly(_context(tmp_path / "complete", data))
    source = _context(tmp_path / "interrupted", data)
    payload = _interrupted(source)
    payload["training_device_type"] = device_type
    payload["training_device_index"] = device_index
    _store(source).save(payload, completed_epoch=1)
    resumed = execute_transformer_anomaly(
        _context(tmp_path / "resumed", data, source="interrupted")
    )
    assert resumed.outputs["summary"]["resumed_from_epoch"] == 0
    assert resumed.outputs["summary"]["resume_status"] == "checkpoint_device_mismatch"
    _assert_same_training(expected, resumed)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA hardware")
def test_cuda_resume_restores_adam_and_rng_and_delivers_portable_model(tmp_path):
    data = _data(tmp_path / "windows.npz")
    expected = execute_transformer_anomaly(
        _context(tmp_path / "complete", data, device="cuda:0")
    )
    source = _context(tmp_path / "interrupted", data, device="cuda:0")
    payload = _interrupted(source)
    assert payload["training_device_type"] == "cuda"
    assert payload["training_device_index"] == 0
    assert len(payload["cuda_rng_states"]) == torch.cuda.device_count()
    assert all(value.device.type == "cpu" for value in payload["cuda_rng_states"])
    assert all(value.device.type == "cpu" for value in payload["model_state_dict"].values())
    for state in payload["optimizer_state_dict"]["state"].values():
        assert all(value.device.type == "cpu" for value in state.values())
    resumed = execute_transformer_anomaly(
        _context(tmp_path / "resumed", data, source="interrupted", device="cuda:0")
    )
    assert resumed.outputs["summary"]["resumed_from_epoch"] == 1
    assert resumed.outputs["summary"]["resume_status"] == "restored"
    _assert_same_training(expected, resumed)
