import hashlib
import json
from pathlib import Path

import pytest
import torch

from dsnnml._paths import io_path
from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.training.data import (
    INPUT_VARIABLES,
    OUTPUT_VARIABLES,
    MockDataConfig,
    make_mock_loaders,
)
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from dsnnml.training.trainer import Trainer, TrainerConfig


def _model():
    return LSTMBlackbox(
        LSTMBlackboxConfig(
            input_dim=7,
            output_dim=3,
            input_variables=list(INPUT_VARIABLES),
            output_variables=list(OUTPUT_VARIABLES),
            hidden_dims=[8],
            seq_len=8,
            dropout=0.0,
        )
    )


def _loaders():
    return make_mock_loaders(
        MockDataConfig(n_samples=96, seq_len=8, batch_size=24)
    )


def _trainer(root: Path):
    return Trainer(
        TrainerConfig(
            epochs=4,
            lr=1e-3,
            early_stopping_patience=10,
            checkpoint_dir=str(root / "checkpoints"),
            output_variables=list(OUTPUT_VARIABLES),
        )
    )


def _store(root: Path, fingerprint="same-inputs"):
    return RunCheckpointStore(
        root / "checkpoints" / "in_progress",
        component="LSTMBlackbox",
        node_id="network",
        execution_fingerprint=fingerprint,
    )


def _indexed_store(jobs_root: Path, run_id: str, fingerprint: str):
    return RunCheckpointStore(
        jobs_root / run_id / "checkpoints" / "in_progress",
        component="LSTMBlackbox",
        node_id="network",
        execution_fingerprint=fingerprint,
        run_id=run_id,
        checkpoint_index=CheckpointIndex(jobs_root),
    )


class _InterruptAfterEpoch:
    def __init__(self, token):
        self.token = token
        self.start = {}

    def run_start(self, **payload):
        self.start = payload

    def epoch(self, record):
        if record["epoch"] == 2:
            self.token.request("simulated crash boundary")

    def run_end(self, **_payload):
        pass


class _CaptureLogger:
    def __init__(self):
        self.start = {}
        self.epochs = []

    def run_start(self, **payload):
        self.start = payload

    def epoch(self, record):
        self.epochs.append(dict(record))

    def run_end(self, **_payload):
        pass


def test_trainer_resumes_optimizer_scheduler_and_history(tmp_path):
    train, val, _ = _loaders()
    source_root = tmp_path / "source"
    token = CancellationToken()
    interrupt = _InterruptAfterEpoch(token)
    source_store = _store(source_root)

    with pytest.raises(CancellationRequested):
        _trainer(source_root).fit(
            _model(),
            train,
            val,
            event_logger=interrupt,
            cancellation_token=token,
            resume_store=source_store,
        )

    manifest = json.loads(
        source_store.manifest_path.read_text(encoding="utf-8")
    )
    assert manifest["completed_epoch"] == 2

    target_root = tmp_path / "target"
    capture = _CaptureLogger()
    result = _trainer(target_root).fit(
        _model(),
        train,
        val,
        event_logger=capture,
        resume_store=_store(target_root),
        resume_source_root=source_store.root,
        resume_source_job_id="source",
    )

    assert result.resumed_from_epoch == 2
    assert result.resume_status == "restored"
    assert result.resume_source_job_id == "source"
    assert [item["epoch"] for item in result.history] == [1, 2, 3, 4]
    assert [item["epoch"] for item in capture.epochs] == [3, 4]
    assert capture.start["resumed_from_epoch"] == 2
    assert not _store(target_root).manifest_path.exists()


@pytest.mark.parametrize("source_identity", [None, {"kind": "lstm-window-tensors-v1", "sha256": "b" * 64}, {"kind": "lstm-window-tensors-v1", "sha256": "a" * 64}])
def test_trainer_checks_loaded_data_before_restoring_weights(tmp_path, source_identity):
    train, val, _ = _loaders()
    source_root = tmp_path / "source"
    token = CancellationToken()
    source_store = _store(source_root)
    with pytest.raises(CancellationRequested):
        _trainer(source_root).fit(
            _model(), train, val, event_logger=_InterruptAfterEpoch(token),
            cancellation_token=token, resume_store=source_store,
            data_fingerprint=source_identity,
        )
    source_hashes = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_store.root.iterdir()}
    target_root = tmp_path / "target"
    identity = {"kind": "lstm-window-tensors-v1", "sha256": "a" * 64}
    capture = _CaptureLogger()
    result = _trainer(target_root).fit(
        _model(), train, val, event_logger=capture, resume_store=_store(target_root),
        resume_source_root=source_store.root, resume_source_job_id="source",
        data_fingerprint=identity,
    )
    matches = source_identity == identity
    assert result.resumed_from_epoch == (2 if matches else 0)
    assert result.resume_status == ("restored" if matches else "checkpoint_data_fingerprint_mismatch")
    assert result.resume_source_job_id == ("source" if matches else "")
    assert [item["epoch"] for item in capture.epochs] == ([3, 4] if matches else [1, 2, 3, 4])
    assert source_hashes == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_store.root.iterdir()}


def test_resume_rejects_execution_fingerprint_change(tmp_path):
    source = _store(tmp_path / "source", fingerprint="old-inputs")
    source.save(
        {"model_state_dict": {}},
        completed_epoch=1,
    )

    checkpoint, reason = _store(
        tmp_path / "target",
        fingerprint="new-inputs",
    ).load(source.root)

    assert checkpoint is None
    assert reason == "execution_fingerprint_mismatch"


def test_resume_rejects_tampered_generation(tmp_path):
    store = _store(tmp_path / "source")
    checkpoint_path = store.save(
        {"model_state_dict": {"weight": torch.ones(1)}},
        completed_epoch=1,
    )
    io_path(checkpoint_path).write_bytes(io_path(checkpoint_path).read_bytes() + b"tampered")

    checkpoint, reason = _store(tmp_path / "target").load(store.root)

    assert checkpoint is None
    assert reason == "checkpoint_size_mismatch"


def test_resume_save_keeps_only_active_generation(tmp_path):
    store = _store(tmp_path / "source")
    first = store.save({"value": torch.tensor(1)}, completed_epoch=1)
    second = store.save({"value": torch.tensor(2)}, completed_epoch=2)

    assert not io_path(first).exists()
    assert io_path(second).exists()
    assert len(list(io_path(store.root).glob("*.pt"))) == 1


def test_batch_pointer_mismatch_is_rejected(tmp_path):
    store = _store(tmp_path / "source")
    store.save({"value": torch.ones(1)}, completed_epoch=0, completed_batches=1)
    manifest = json.loads(store.manifest_path.read_text(encoding="utf-8"))
    manifest["completed_batches"] = 2
    store.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    assert store.load(store.root) == (None, "checkpoint_batch_mismatch")


def test_global_epoch_index_restores_highest_compatible_epoch(tmp_path):
    jobs_root = tmp_path / "jobs"
    fingerprint = "a" * 64
    older = _indexed_store(jobs_root, "older", fingerprint)
    newer = _indexed_store(jobs_root, "newer", fingerprint)
    older.save({"value": torch.tensor(2)}, completed_epoch=2)
    newer.save({"value": torch.tensor(4)}, completed_epoch=4)

    restore = _indexed_store(jobs_root, "target", fingerprint).restore(None)

    assert restore.status == "restored"
    assert restore.source_job_id == "newer"
    assert restore.payload is not None
    assert restore.payload["completed_epoch"] == 4
    assert restore.payload["value"].item() == 4


def test_direct_epoch_source_takes_priority_over_newer_global_candidate(tmp_path):
    jobs_root = tmp_path / "jobs"
    fingerprint = "b" * 64
    direct = _indexed_store(jobs_root, "direct", fingerprint)
    global_store = _indexed_store(jobs_root, "global", fingerprint)
    direct.save({"value": torch.tensor(2)}, completed_epoch=2)
    global_store.save({"value": torch.tensor(5)}, completed_epoch=5)

    restore = _indexed_store(jobs_root, "target", fingerprint).restore(
        direct.root,
        source_job_id="direct",
    )

    assert restore.status == "restored"
    assert restore.source_job_id == "direct"
    assert restore.payload is not None
    assert restore.payload["completed_epoch"] == 2


def test_global_epoch_index_prunes_tampered_candidate_and_uses_next(tmp_path):
    jobs_root = tmp_path / "jobs"
    fingerprint = "c" * 64
    fallback = _indexed_store(jobs_root, "fallback", fingerprint)
    tampered = _indexed_store(jobs_root, "tampered", fingerprint)
    fallback.save({"value": torch.tensor(2)}, completed_epoch=2)
    tampered_path = tampered.save(
        {"value": torch.tensor(4)},
        completed_epoch=4,
    )
    io_path(tampered_path).write_bytes(io_path(tampered_path).read_bytes() + b"tampered")

    restore = _indexed_store(jobs_root, "target", fingerprint).restore(None)

    assert restore.status == "restored"
    assert restore.source_job_id == "fallback"
    assert restore.payload is not None
    assert restore.payload["completed_epoch"] == 2
    index = CheckpointIndex(jobs_root)
    remaining = index.epoch_candidates(
        component="LSTMBlackbox",
        node_id="network",
        execution_fingerprint=fingerprint,
    )
    assert [item.source_job_id for item in remaining] == ["fallback"]


def test_successful_clear_removes_epoch_index_entry(tmp_path):
    jobs_root = tmp_path / "jobs"
    fingerprint = "d" * 64
    store = _indexed_store(jobs_root, "source", fingerprint)
    store.save({"value": torch.tensor(1)}, completed_epoch=1)
    assert CheckpointIndex(jobs_root).epoch_count() == 1

    store.clear()

    assert CheckpointIndex(jobs_root).epoch_count() == 0
    assert not store.manifest_path.exists()


@pytest.mark.parametrize("archive", [b"", b"x", b"bad"])
def test_unreadable_archive_uses_next_global_candidate(tmp_path, archive):
    jobs_root = tmp_path / "jobs"
    fingerprint = "e" * 64
    fallback = _indexed_store(jobs_root, "fallback", fingerprint)
    broken = _indexed_store(jobs_root, "broken", fingerprint)
    fallback.save({"value": torch.tensor(1)}, completed_epoch=1)
    generation = broken.save({"value": torch.tensor(2)}, completed_epoch=2)
    io_path(generation).write_bytes(archive)
    manifest = json.loads(broken.manifest_path.read_text(encoding="utf-8"))
    manifest.update(size_bytes=len(archive), sha256=hashlib.sha256(archive).hexdigest())
    broken.manifest_path.write_text(json.dumps(manifest), encoding="utf-8")

    restored = _indexed_store(jobs_root, "target", fingerprint).restore(None)

    assert restored.status == "restored"
    assert restored.source_job_id == "fallback"
    assert restored.payload["value"].item() == 1
    assert CheckpointIndex(jobs_root).epoch_count() == 1


def test_non_utf8_manifest_is_an_unreadable_candidate(tmp_path):
    source = _store(tmp_path / "source")
    source.manifest_path.write_bytes(b"\xff")

    payload, status = _store(tmp_path / "target").load(source.root)

    assert payload is None
    assert status == "manifest_unreadable"


@pytest.mark.parametrize("operation", ["stat", "hash"])
def test_generation_disappearing_during_read_is_rejected(tmp_path, monkeypatch, operation):
    from dsnnml._paths import plain_path
    source = _store(tmp_path / "source")
    generation = source.save({"value": torch.tensor(1)}, completed_epoch=1)
    original_stat = Path.stat
    calls = 0

    def failing_stat(path, *args, **kwargs):
        nonlocal calls
        if plain_path(path) == generation:
            calls += 1
            # resolve/is_file succeed; the size lookup loses the race.
            if calls == 2:
                raise FileNotFoundError("checkpoint generation was replaced")
        return original_stat(path, *args, **kwargs)

    original_open = Path.open

    def failing_open(path, *args, **kwargs):
        if plain_path(path) == generation:
            raise PermissionError("checkpoint generation is temporarily unreadable")
        return original_open(path, *args, **kwargs)

    if operation == "stat":
        monkeypatch.setattr(Path, "stat", failing_stat)
    else:
        monkeypatch.setattr(Path, "open", failing_open)

    payload, status = _store(tmp_path / "target").load(source.root)

    assert payload is None
    assert status == "checkpoint_unreadable"


def test_trainer_restores_global_epoch_candidate_and_reports_actual_source(
    tmp_path,
):
    jobs_root = tmp_path / "jobs"
    fingerprint = "f" * 64
    train, val, _ = _loaders()
    source_root = jobs_root / "source"
    source_store = _indexed_store(jobs_root, "source", fingerprint)
    token = CancellationToken()

    with pytest.raises(CancellationRequested):
        _trainer(source_root).fit(
            _model(),
            train,
            val,
            event_logger=_InterruptAfterEpoch(token),
            cancellation_token=token,
            resume_store=source_store,
        )

    target_root = jobs_root / "target"
    result = _trainer(target_root).fit(
        _model(),
        train,
        val,
        resume_store=_indexed_store(jobs_root, "target", fingerprint),
    )

    assert result.resumed_from_epoch == 2
    assert result.resume_status == "restored"
    assert result.resume_source_job_id == "source"
    assert [item["epoch"] for item in result.history] == [1, 2, 3, 4]
