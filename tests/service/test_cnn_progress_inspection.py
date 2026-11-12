"""Pinned CPU checkpoint inspection must never become implicit training."""

import shutil

import pytest
import torch

from dsnnml._paths import io_path
from dsnnml.service.cnn_execution import _parameters, execute_cnn_field
from dsnnml.service.node_runner import NodeRuntimeResources
from dsnnml.service.tpe_cnn_evidence import candidate_fingerprint, cnn_progress
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_cnn_resume import _context, _data, _interrupted, _store
from tests.service.test_tpe_cnn_completion import prepared


def _files(root):
    root = io_path(root)
    return {str(path.relative_to(root)): path.read_bytes()
            for path in root.rglob("*") if path.is_file()}


def _forbid_writes(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("inspection trained, exported, logged or updated checkpoint/index")

    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    monkeypatch.setattr(torch.onnx, "export", forbidden)
    monkeypatch.setattr(RunCheckpointStore, "save", forbidden)
    monkeypatch.setattr("dsnnml.service.checkpoint_index.CheckpointIndex", forbidden)
    monkeypatch.setattr("dsnnml.training.logger.TrainingLogger", forbidden)


def test_long_workspace_inspection_preserves_checkpoint_bytes(tmp_path, monkeypatch):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"))
    _interrupted(context)
    context.cancellation_token = None
    # Keep the Run root representable by the existing runtime contract while
    # its checkpoint directory exceeds the ordinary Windows path limit.
    long_root = tmp_path / ("a" * (235 - len(str(tmp_path)))) / "run"
    assert len(str(long_root)) == 240
    assert len(str(long_root / "checkpoints" / "in_progress")) > 260
    shutil.copytree(io_path(context.runtime.local_workspace()), io_path(long_root))
    context.runtime = NodeRuntimeResources.from_local_workspace("run", long_root, device="cpu")
    before = _files(tmp_path)
    _forbid_writes(monkeypatch)
    result = execute_cnn_field(context, _inspect_progress=(1, 0))
    assert result.outputs["completed_epoch"] == 1
    assert result.outputs["training_performed"] is False
    assert _files(tmp_path) == before


@pytest.mark.parametrize("complete", [False, True])
def test_cpu_inspection_preserves_files_and_rng(tmp_path, monkeypatch, complete):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"))
    if complete:
        execute_cnn_field(context, _selection_only=True)
        epoch = 3
    else:
        _interrupted(context)
        context.cancellation_token = None
        epoch = 1
    before, rng = _files(tmp_path), torch.get_rng_state().clone()
    _forbid_writes(monkeypatch)
    result = execute_cnn_field(context, _inspect_progress=(epoch, 0))
    assert result.outputs["completed_epoch"] == epoch
    assert result.outputs["training_performed"] is False
    assert result.outputs["recovery_authorized"] is False
    assert _files(tmp_path) == before
    assert torch.equal(torch.get_rng_state(), rng)


@pytest.mark.parametrize("change", ["progress", "metric", "missing"])
def test_inspection_rejects_invalid_checkpoint_without_fallback(tmp_path, monkeypatch, change):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"))
    if change != "missing":
        payload = _interrupted(context)
        context.cancellation_token = None
        if change == "metric":
            payload["best_val_loss"] += 1
            _store(context).save(payload, completed_epoch=1)
    before = _files(tmp_path)
    _forbid_writes(monkeypatch)
    with pytest.raises(ValueError):
        execute_cnn_field(context, _inspect_progress=(2 if change == "progress" else 1, 0))
    assert _files(tmp_path) == before


def test_tpe_progress_pins_checkpoint_and_does_not_complete_journal(tmp_path, monkeypatch):
    journal, context = prepared(tmp_path)
    state = journal.read()
    event = state["state"]["history"][-1]
    before = _files(tmp_path)
    _forbid_writes(monkeypatch)
    result = cnn_progress(journal.identity, event, context, tmp_path)
    repeated = cnn_progress(journal.identity, event, context, tmp_path,
                            expected=result["checkpoint"])
    assert repeated == result
    assert result["progress"]["completed_epoch"] == 1
    assert journal.read() == state
    assert _files(tmp_path) == before
    bad = dict(result["checkpoint"], sha256="0" * 64)
    with pytest.raises(ValueError):
        cnn_progress(journal.identity, event, context, tmp_path, expected=bad)


def test_tpe_partial_progress_is_numerically_verified(tmp_path, monkeypatch):
    journal, context = prepared(tmp_path, train=False, reserve=False)
    event = journal.read()["state"]["history"][-1]
    context.payload["parameters"]["epochs"] = 3
    context.execution_fingerprint = candidate_fingerprint(journal.identity, event, _parameters(context))
    journal.reserve_cnn(1, context)
    _interrupted(context)
    context.cancellation_token = None
    before = _files(tmp_path)
    _forbid_writes(monkeypatch)
    result = cnn_progress(journal.identity, event, context, tmp_path)
    assert result["progress"]["completed_epoch"] == 1
    assert result["progress"]["total_epochs"] == 3
    assert _files(tmp_path) == before


@pytest.mark.parametrize("progress", [(0, 0), (True, 0), (-1, 0), [1, 0], (1,)])
def test_inspection_rejects_invalid_progress_before_runtime(tmp_path, monkeypatch, progress):
    context = _context(tmp_path / "run", _data(tmp_path / "data.npz"))
    _forbid_writes(monkeypatch)
    with pytest.raises(ValueError):
        execute_cnn_field(context, _inspect_progress=progress)
