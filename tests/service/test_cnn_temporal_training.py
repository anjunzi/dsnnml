"""Real tiny CPU updates and exact complete-epoch recovery, not public delivery."""

import copy
import json
import shutil

import numpy as np
import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.cnn_temporal_source import _hash
from dsnnml.service.cnn_temporal_stage import prepare_cnn_temporal_stage
from dsnnml.service.cnn_temporal_training import run_cnn_temporal_training
from dsnnml.training.cnn_temporal_training import fit_cnn_temporal, training_parameters
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import source as source
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_cnn_temporal_stage import case as case

OPTIONS = {"epochs": 3, "batch_size": 2, "lr": .001, "seed": 31, "hidden_dims": [4, 3], "dropout": .2}


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: pytest.fail("CPU-only training"))


class Interrupt(CancellationToken):
    def __init__(self, point="cnn_temporal_epoch_complete", number=1):
        super().__init__()
        self.point, self.number, self.seen = point, number, 0

    def raise_if_requested(self, safe_point=""):
        if safe_point == self.point:
            self.seen += 1
            if self.seen == self.number:
                self.request("tiny CPU training interruption")
        super().raise_if_requested(safe_point)


def workspace(case, name):
    result = {**case, "workspace": case["workspace"].parent / name}
    result["workspace"].mkdir(exist_ok=True)
    return result


@pytest.mark.parametrize("epoch", [1, 3])
def test_exact_dropout_epoch_resume_and_completed_epoch_no_updates(case, epoch, monkeypatch):
    parent_before, rng = files(case["parent"]), torch.get_rng_state().clone()
    baseline = run_cnn_temporal_training(**workspace(case, "baseline"), training=OPTIONS)
    assert torch.equal(rng, torch.get_rng_state())
    interrupted = workspace(case, "interrupted")
    with pytest.raises(CancellationRequested):
        run_cnn_temporal_training(**interrupted, training=OPTIONS, cancellation_token=Interrupt(number=epoch))
    event_path = interrupted["workspace"] / "events.jsonl"
    events = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines()]
    assert [e["epoch"] for e in events if e["event"] == "epoch"] == list(range(1, epoch + 1))
    assert not any(e["event"] == "run_end" for e in events)
    assert torch.equal(rng, torch.get_rng_state())
    updates, original = [], torch.optim.Adam.step
    def step(optimizer, *args, **kwargs):
        updates.append(1)
        return original(optimizer, *args, **kwargs)
    monkeypatch.setattr(torch.optim.Adam, "step", step)
    resumed = run_cnn_temporal_training(**interrupted, training=OPTIONS)
    events = [json.loads(line) for line in event_path.read_text(encoding="utf-8").splitlines()]
    assert [e["epoch"] for e in events if e["event"] == "epoch"] == [1, 2, 3]
    assert [e for e in events if e["event"] == "run_start"][-1]["resumed_from_epoch"] == epoch
    assert resumed.fit.resumed_from_epoch == epoch
    assert len(updates) == (3 - epoch) * 3
    assert resumed.fit.history == baseline.fit.history and resumed.fit.best_epoch == baseline.fit.best_epoch
    for key, value in baseline.fit.model.state_dict().items():
        assert torch.equal(value, resumed.fit.model.state_dict()[key]), key
    assert files(case["parent"]) == parent_before and torch.equal(rng, torch.get_rng_state())
    assert all(not m.training for m in resumed.fit.model.encoder.modules())


def test_explicit_sibling_resume_keeps_source_and_rehomes_final_checkpoint(case):
    source_case = workspace(case, "source-run")
    finished = run_cnn_temporal_training(**source_case, training=OPTIONS)
    before = files(source_case["workspace"])
    target = workspace(case, "target-run")
    shutil.copyfile(finished.stage.artifact_path, target["workspace"] / finished.stage.artifact_path.name)
    result = run_cnn_temporal_training(**target, training=OPTIONS, expected_artifact_sha256=finished.stage.artifact_sha256,
                                      resume_from_run="source-run")
    assert result.fit.resumed_from_epoch == 3 and result.checkpoint_manifest.is_file()
    assert files(source_case["workspace"]) == before
    assert result.fit.history == finished.fit.history
    assert run_cnn_temporal_training(**target, training=OPTIONS).fit.resumed_from_epoch == 3


def test_event_write_failure_preserves_checkpoint_without_replaying_epoch(case, monkeypatch):
    from dsnnml.training.logger import TrainingLogger
    baseline = run_cnn_temporal_training(**workspace(case, "event-baseline"), training=OPTIONS)
    target = workspace(case, "event-failure")
    with monkeypatch.context() as patch:
        def fail(log, record):
            raise OSError("test-owned event sink failure")
        patch.setattr(TrainingLogger, "epoch", fail)
        with pytest.raises(OSError, match="event sink failure"):
            run_cnn_temporal_training(**target, training=OPTIONS)
    result = run_cnn_temporal_training(**target, training=OPTIONS)
    assert result.fit.resumed_from_epoch == 1
    assert result.fit.history == baseline.fit.history
    for key, value in baseline.fit.model.state_dict().items():
        assert torch.equal(value, result.fit.model.state_dict()[key]), key
    events = [json.loads(line) for line in (target["workspace"] / "events.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [e["epoch"] for e in events if e["event"] == "epoch"] == [2, 3]
    assert [e for e in events if e["event"] == "run_start"][-1]["resumed_from_epoch"] == 1


@pytest.mark.parametrize("fault", ["frozen_weight", "buffer", "adam_step", "adam_nan", "sampler", "rng",
    "history", "best_epoch", "context", "missing_weight", "nan_weight"])
def test_corrupt_semantic_checkpoint_never_changes_rng_or_encoder(case, fault):
    stage = prepare_cnn_temporal_stage(**case)
    checkpoints = []
    fit_cnn_temporal(stage, OPTIONS, on_epoch=checkpoints.append)
    payload = copy.deepcopy(checkpoints[0])
    if fault == "frozen_weight":
        key = next(k for k in payload["model_state_dict"] if k.startswith("encoder.conv") and k.endswith("weight"))
        payload["model_state_dict"][key].add_(1)
        payload["best_state_dict"][key].add_(1)
    elif fault == "buffer":
        payload["model_state_dict"]["network.output_std"].mul_(2)
    elif fault.startswith("adam"):
        state = next(iter(payload["optimizer_state_dict"]["state"].values()))
        state["step"].add_(1) if fault == "adam_step" else state["exp_avg"].fill_(float("nan"))
    elif fault == "sampler":
        payload["sampler_state"] = torch.Generator().manual_seed(888).get_state()
    elif fault == "rng":
        payload["torch_rng_state"] = torch.ones(1, dtype=torch.uint8)
    elif fault == "history":
        payload["history"][0]["val_loss"] = -1
    elif fault == "best_epoch":
        payload["best_epoch"] = 0
    elif fault == "context":
        payload["context"]["feature_artifact_sha256"] = "0" * 64
    elif fault == "missing_weight":
        payload["model_state_dict"].pop(next(iter(payload["model_state_dict"])))
    else:
        payload["model_state_dict"]["network.output_proj.weight"].fill_(float("nan"))
    rng, encoder = torch.get_rng_state().clone(), copy.deepcopy(stage.encoder.state_dict())
    with pytest.raises((ValueError, RuntimeError), match="frozen encoder" if fault == "frozen_weight" else None):
        fit_cnn_temporal(stage, OPTIONS, resume=payload)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value, stage.encoder.state_dict()[key]) for key, value in encoder.items())


@pytest.mark.parametrize("fault", ["corrupt_bytes", "missing_generation", "changed_options", "missing_source"])
def test_persisted_recovery_rejects_without_fallback(case, fault):
    with pytest.raises(CancellationRequested):
        run_cnn_temporal_training(**case, training=OPTIONS, cancellation_token=Interrupt())
    root = case["workspace"] / "cnn_temporal_training"
    manifest = next(root.glob("*-resume.json"))
    record = json.loads(manifest.read_text(encoding="utf-8"))
    options, extra = copy.deepcopy(OPTIONS), {}
    if fault == "corrupt_bytes":
        (root / record["checkpoint_file"]).write_bytes(b"bad")
    elif fault == "missing_generation":
        (root / record["checkpoint_file"]).unlink()
    elif fault == "changed_options":
        options["lr"] = .002
    else:
        case = workspace(case, "fresh-run")
        extra["resume_from_run"] = "absent-run"
    before = files(root)
    with pytest.raises(ValueError):
        run_cnn_temporal_training(**case, training=options, **extra)
    assert files(root) == before


def test_test_labels_never_enter_training_or_selection(case):
    stage = prepare_cnn_temporal_stage(**case)
    original = stage.window
    # Preserve stage identity to isolate mathematical use of labels; service
    # would reject a changed actual file/identity during checkpoint recovery.
    from unittest.mock import patch
    def no_test(split, index):
        assert split != "test", "training kernel consumed test labels"
        return original(split, index)
    with patch.object(type(stage), "window", lambda self, split, index: no_test(split, index)):
        result = fit_cnn_temporal(stage, OPTIONS)
    assert result.best_epoch == min(range(3), key=lambda i: result.history[i]["val_loss"]) + 1
    mean, scale = stage.data.target_statistics()
    np.testing.assert_array_equal(result.model.network.output_mean.numpy(), mean)
    np.testing.assert_array_equal(result.model.network.output_std.numpy(), scale)


@pytest.mark.parametrize("key,value", [("epochs", 0), ("epochs", True), ("batch_size", 257), ("lr", float("nan")),
    ("lr", 10**1000), ("seed", -1), ("hidden_dims", [True]), ("dropout", .9), ("unknown", 1)])
def test_invalid_training_parameters(key, value):
    with pytest.raises(ValueError):
        training_parameters({key: value})


def test_storage_failure_keeps_last_complete_epoch(case, monkeypatch):
    original = RunCheckpointStore.save
    def save(store, payload, **kwargs):
        if kwargs["completed_epoch"] == 2:
            raise OSError("simulated checkpoint persistence failure")
        return original(store, payload, **kwargs)
    monkeypatch.setattr(RunCheckpointStore, "save", save)
    with pytest.raises(OSError):
        run_cnn_temporal_training(**case, training=OPTIONS)
    monkeypatch.setattr(RunCheckpointStore, "save", original)
    resumed = run_cnn_temporal_training(**case, training=OPTIONS)
    assert resumed.fit.resumed_from_epoch == 1
    store = RunCheckpointStore(case["workspace"] / "cnn_temporal_training", component="LSTMBlackbox", node_id="cnn_temporal_lstm",
                               execution_fingerprint=_hash(resumed.fit.context))
    payload, status = store.load(store.root)
    assert status == "restored" and payload["training"]["completed_epoch"] == 3


def test_partial_epoch_replays_from_last_complete_boundary(case):
    baseline = run_cnn_temporal_training(**workspace(case, "baseline"), training=OPTIONS)
    with pytest.raises(CancellationRequested):
        run_cnn_temporal_training(**case, training=OPTIONS,
                                  cancellation_token=Interrupt("cnn_temporal_train_batch", number=5))
    result = run_cnn_temporal_training(**case, training=OPTIONS)
    assert result.fit.resumed_from_epoch == 1 and result.fit.history == baseline.fit.history
    assert all(torch.equal(value, result.fit.model.state_dict()[key]) for key, value in baseline.fit.model.state_dict().items())


def test_interruption_before_first_checkpoint_starts_fresh_without_false_resume(case):
    with pytest.raises(CancellationRequested):
        run_cnn_temporal_training(**case, training=OPTIONS, cancellation_token=Interrupt("cnn_temporal_train_batch"))
    assert not list((case["workspace"] / "cnn_temporal_training").iterdir())
    result = run_cnn_temporal_training(**case, training=OPTIONS)
    assert result.fit.resumed_from_epoch == 0


def test_physical_prediction_matches_cached_after_fit(case):
    result = run_cnn_temporal_training(**case, training=OPTIONS)
    x, _ = result.stage.window("test", 0)
    grids, _ = result.stage.data.window("test", 0)
    with torch.no_grad():
        cached = result.fit.model.forward_features(torch.from_numpy(x.copy()[None]))
        physical = result.fit.model(torch.from_numpy(grids.copy().reshape(1, -1)))
    torch.testing.assert_close(cached, physical, rtol=1e-5, atol=1e-5)
