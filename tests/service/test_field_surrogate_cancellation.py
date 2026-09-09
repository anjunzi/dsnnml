"""Cancellation and bounded validation at the FieldSurrogate execution seam."""

from __future__ import annotations

import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.models.field_surrogate import FieldSurrogate
from dsnnml.service.field_surrogate_execution import execute_field_surrogate
from dsnnml.service.node_runner import NodeExecutionContext, NodeRuntimeResources
from dsnnml.training.resume_checkpoint import RunCheckpointStore


def _dataset(path):
    axis = np.linspace(0, 1, 3, dtype=np.float32)
    x, y = np.meshgrid(axis, axis, indexing="ij")
    coords = np.stack([x.reshape(-1), y.reshape(-1)], axis=1)
    t = np.arange(40, dtype=np.float32)
    conditions = np.stack([np.sin(t / 5), np.cos(t / 7)], axis=1)
    fields = conditions @ np.stack([coords[:, 0] + 0.2, coords[:, 1] - 0.3])
    np.savez_compressed(
        path, conditions=conditions, coarse_fields=fields, dense_fields=fields,
        coarse_coords=coords, dense_coords=coords,
    )
    return path


def _context(workspace, data, *, token=None, export=False, epochs=2):
    workspace.mkdir(parents=True, exist_ok=True)
    return NodeExecutionContext(
        component="FieldSurrogate", node_id="surrogate", stage_id="stage-1",
        execution_fingerprint="a" * 64,
        inputs={"training_data": ArtifactRef.from_local_file("fields", data, format="npz")},
        payload={"parameters": {
            "n_modes": 2, "hidden_dims": [4], "seq_len": 2,
            "epochs": epochs, "batch_size": 4, "dropout": 0.0,
        }},
        runtime=NodeRuntimeResources.from_local_workspace(
            workspace.name, workspace, metadata={"overrides": {"export_onnx": export}},
        ),
        cancellation_token=token,
    )


class _CancelAt(CancellationToken):
    def __init__(self, point, occurrence=1):
        super().__init__()
        self.point = point
        self.occurrence = occurrence
        self.seen = 0

    def raise_if_requested(self, safe_point=""):
        if safe_point == self.point:
            self.seen += 1
            if self.seen == self.occurrence:
                self.request("stop field surrogate safely")
        super().raise_if_requested(safe_point)


def test_cancel_during_second_epoch_preserves_only_the_first_complete_epoch(tmp_path):
    data = _dataset(tmp_path / "fields.npz")
    # 28 training rows -> 27 windows, batch size 4 -> 7 batches per epoch.
    token = _CancelAt("field_surrogate_train_batch", occurrence=8)
    context = _context(tmp_path / "source", data, token=token)
    with pytest.raises(CancellationRequested, match="field_surrogate_train_batch"):
        execute_field_surrogate(context)
    workspace = context.runtime.local_workspace()
    assert not (workspace / "card.json").exists()
    assert not (workspace / "onnx" / "field_surrogate_step.onnx").exists()
    store = RunCheckpointStore(
        workspace / "checkpoints" / "in_progress", component=context.component,
        node_id=context.node_id, execution_fingerprint=context.execution_fingerprint,
    )
    checkpoint, status = store.load(store.root)
    assert status == "restored"
    assert checkpoint["completed_epoch"] == 1
    assert len(checkpoint["history"]) == 1
    events = [json.loads(line) for line in (workspace / "events.jsonl").read_text().splitlines()]
    assert [event["epoch"] for event in events if event["event"] == "epoch"] == [1]
    assert not any(event["event"] == "run_end" for event in events)


def test_validation_can_be_canceled_between_window_batches(tmp_path):
    data = _dataset(tmp_path / "fields.npz")
    token = _CancelAt("field_surrogate_validation_batch", occurrence=2)
    context = _context(tmp_path / "source", data, token=token)
    with pytest.raises(CancellationRequested, match="field_surrogate_validation_batch"):
        execute_field_surrogate(context)
    workspace = context.runtime.local_workspace()
    assert not (workspace / "card.json").exists()
    # An epoch is not complete until all validation batches are evaluated.
    assert not list((workspace / "checkpoints" / "in_progress").glob("*-resume.json"))


@pytest.mark.parametrize("point", [
    "field_surrogate_before_read", "field_surrogate_after_read",
    "field_surrogate_before_fit", "field_surrogate_after_fit",
    "field_surrogate_before_test", "field_surrogate_after_test",
    "field_surrogate_before_export", "field_surrogate_after_export",
])
def test_canceled_execution_never_publishes_a_card_or_partial_onnx(tmp_path, point):
    data = _dataset(tmp_path / "fields.npz")
    context = _context(tmp_path / "run", data, token=_CancelAt(point), export=True, epochs=1)
    with pytest.raises(CancellationRequested, match=point):
        execute_field_surrogate(context)
    workspace = context.runtime.local_workspace()
    assert not (workspace / "card.json").exists()
    assert not (workspace / "onnx" / "field_surrogate_step.onnx").exists()
    assert not list((workspace / "onnx").glob("*.tmp"))


def test_validation_loss_matches_full_tensor_mse_with_a_short_final_batch(tmp_path):
    data = _dataset(tmp_path / "fields.npz")
    context = _context(tmp_path / "run", data, epochs=1)
    result = execute_field_surrogate(context)
    checkpoint = torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    with np.load(data) as bundle:
        conditions = torch.from_numpy(bundle["conditions"])
        fields = torch.from_numpy(bundle["coarse_fields"])
        coords = torch.from_numpy(bundle["coarse_coords"])
    model, _ = FieldSurrogate.assemble(
        fields[:28], coords, coords, cond_dim=2, n_vars=1, n_modes=2,
        hidden_dims=[4], seq_len=2, dropout=0.0,
    )
    model.load_state_dict(checkpoint["state_dict"])
    model.eval()
    # Six validation rows produce five two-step windows: batches of 4 and 1.
    # Independently evaluate all five at once, using the delivered epoch weights.
    validation_x = torch.stack([conditions[start : start + 2] for start in range(28, 33)])
    with torch.no_grad():
        coefficients = model.encode_field(fields)
        validation_y = torch.stack([
            coefficients[start : start + 2] for start in range(28, 33)
        ])
        expected = float(torch.nn.functional.mse_loss(model(validation_x), validation_y))
    assert checkpoint["history"][0]["val_loss"] == pytest.approx(expected, rel=1e-6, abs=1e-8)


def test_canceled_export_preserves_existing_delivery_and_removes_only_its_temporary_file(tmp_path):
    data = _dataset(tmp_path / "fields.npz")
    context = _context(
        tmp_path / "run", data, token=_CancelAt("field_surrogate_after_export"),
        export=True, epochs=1,
    )
    workspace = context.runtime.local_workspace()
    destination = workspace / "onnx" / "field_surrogate_step.onnx"
    destination.parent.mkdir()
    destination.write_bytes(b"previous completed delivery")
    unrelated = destination.parent / "unrelated.tmp"
    unrelated.write_bytes(b"owned by another operation")
    with pytest.raises(CancellationRequested):
        execute_field_surrogate(context)
    assert destination.read_bytes() == b"previous completed delivery"
    assert list(destination.parent.glob("*.tmp")) == [unrelated]
    assert not (workspace / "card.json").exists()


def test_cancellation_during_checkpoint_storage_is_not_swallowed_as_a_runtime_error(
    tmp_path, monkeypatch,
):
    data = _dataset(tmp_path / "fields.npz")
    context = _context(tmp_path / "run", data, epochs=1)
    original = os.replace

    def interrupted_storage(source, destination, *args, **kwargs):
        if Path(destination).name.endswith("-resume.json"):
            raise CancellationRequested("storage interrupted", "checkpoint_storage")
        return original(source, destination, *args, **kwargs)

    monkeypatch.setattr(os, "replace", interrupted_storage)
    with pytest.raises(CancellationRequested, match="checkpoint_storage"):
        execute_field_surrogate(context)
    assert not (context.runtime.local_workspace() / "card.json").exists()
