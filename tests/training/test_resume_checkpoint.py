import json
from pathlib import Path

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.models.lstm_blackbox import LSTMBlackbox, LSTMBlackboxConfig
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
    checkpoint_path.write_bytes(checkpoint_path.read_bytes() + b"tampered")

    checkpoint, reason = _store(tmp_path / "target").load(store.root)

    assert checkpoint is None
    assert reason == "checkpoint_size_mismatch"


def test_resume_save_keeps_only_active_generation(tmp_path):
    store = _store(tmp_path / "source")
    first = store.save({"value": torch.tensor(1)}, completed_epoch=1)
    second = store.save({"value": torch.tensor(2)}, completed_epoch=2)

    assert not first.exists()
    assert second.exists()
    assert len(list(store.root.glob("*.pt"))) == 1
