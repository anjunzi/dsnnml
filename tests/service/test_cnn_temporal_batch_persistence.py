"""Real frozen-CNN stage persistence with at most two CPU epochs per fit."""

import json
import shutil

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_temporal_training import run_cnn_temporal_training
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_cnn_temporal_batch_training import OPTIONS
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import source as source  # noqa: F401
from tests.service.test_cnn_temporal_source import trained_source as trained_source  # noqa: F401
from tests.service.test_cnn_temporal_stage import case as case  # noqa: F401
from tests.service.test_cnn_temporal_training import Interrupt, workspace


def run(case, name, source=None, **extra):
    target = workspace(case, name)
    if source:
        origin = case["workspace"].parent / source
        for artifact in origin.glob("cnn_temporal_features*.npz"):
            shutil.copyfile(artifact, target["workspace"] / artifact.name)
    return run_cnn_temporal_training(**target, training=OPTIONS, resume_from_run=source,
                                     checkpoint_interval_batches=1, **extra)


def events(case, name):
    path = case["workspace"].parent / name / "events.jsonl"
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines()]


@pytest.mark.parametrize("boundary", ["first", "tail", "cancel"])
def test_batch_retry_matches_default_and_rehomes_terminal(case, monkeypatch, boundary):  # noqa: F811
    before, rng = files(case["parent"]), torch.get_rng_state().clone()
    baseline = run_cnn_temporal_training(**workspace(case, "baseline"), training=OPTIONS)
    original = RunCheckpointStore.save
    count = 2 if boundary == "tail" else 1
    if boundary == "cancel":
        with pytest.raises(CancellationRequested):
            run(case, "interrupted", cancellation_token=Interrupt("cnn_temporal_train_batch_complete"))
    else:
        def fail(self, payload, **kwargs):
            original(self, payload, **kwargs)
            if kwargs.get("completed_batches") == count:
                raise OSError("test CNN batch committed")
        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", fail)
            with pytest.raises(OSError, match="batch committed"):
                run(case, "interrupted")
    origin = case["workspace"].parent / "interrupted"
    source_before = files(origin)
    assert not any(e["event"] == "epoch" for e in events(case, "interrupted"))
    actual = run(case, "retry", "interrupted")
    assert actual.fit.resumed_from_epoch == 0 and actual.fit.resumed_from_batch == count
    assert actual.fit.history == baseline.fit.history
    assert all(torch.equal(v, actual.fit.model.state_dict()[k]) for k, v in baseline.fit.model.state_dict().items())
    start = next(e for e in events(case, "retry") if e["event"] == "run_start")
    assert start["resume_source_job_id"] == "interrupted"
    assert start["resumed_from_batch"] == count and start["resume_granularity"] == "completed_batch"
    assert files(origin) == source_before
    retry_before = files(case["workspace"].parent / "retry")
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("terminal must not update"))
    terminal = run(case, "terminal", "retry", require_completed=True)
    assert terminal.fit.resumed_from_epoch == 2 and terminal.fit.resumed_from_batch == 0
    assert terminal.checkpoint_manifest.is_file() and terminal.fit.history == baseline.fit.history
    assert files(case["workspace"].parent / "retry") == retry_before
    assert files(case["parent"]) == before and torch.equal(rng, torch.get_rng_state())
    assert not any(e["event"] == "epoch" for e in events(case, "terminal"))
    with pytest.raises(ValueError):
        run(case, "missing-target", "absent")


@pytest.mark.parametrize("fault", ["count", "bool_count", "interval", "schema", "component"])
def test_bad_envelope_rejected_before_updates(case, monkeypatch, fault):  # noqa: F811
    original = RunCheckpointStore.save
    def alter(self, payload, **kwargs):
        if kwargs.get("completed_batches") == 1:
            if fault == "count":
                kwargs["completed_batches"] = 2
            elif fault == "bool_count":
                payload["training"]["completed_batches"] = True
            elif fault == "interval":
                payload["training"]["checkpoint_interval_batches"] = 2
            elif fault == "schema":
                payload["training"]["schema"] = "temporal-ordinary-batch-v1"
            else:
                self.component = "JointTemporalField"
            original(self, payload, **kwargs)
            raise OSError("test malformed CNN envelope")
        return original(self, payload, **kwargs)
    with monkeypatch.context() as patch:
        patch.setattr(RunCheckpointStore, "save", alter)
        with pytest.raises(OSError, match="malformed CNN"):
            run(case, "bad-source")
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("invalid must not update"))
    with pytest.raises(ValueError):
        run(case, "rejected", "bad-source")
