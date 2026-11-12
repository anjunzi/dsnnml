"""Ordinary Joint batches preserve projection and initialization evidence."""

import hashlib
import math

import pytest
import torch

from dsnnml.models.reduction import PODReducer
from dsnnml.training.joint_temporal import fit_joint_temporal
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.training.test_temporal_field_training import dataset


def setup(tmp_path, dropout=.2):
    data = dataset(tmp_path)
    params = dict(field_variables=["pressure"], point_ids=["a", "b", "c"], sequence_length=3,
                  n_modes=2, hidden_dims=[4, 3], decoder_hidden=4, dropout=dropout, epochs=2, batch_size=7)
    return data, params


@pytest.mark.parametrize("dropout", [0., .2])
@pytest.mark.parametrize("boundary", ["first", "tail", "second_first", "last", "tail_sparse", "last_sparse"])
def test_disk_roundtrip_does_not_refit_pod(tmp_path, monkeypatch, dropout, boundary):
    data, params = setup(tmp_path, dropout)
    def fit(**extra):
        return fit_joint_temporal(data, params, training_id="ordinary-joint", **extra)
    baseline = fit()
    count = math.ceil(len(data.plans["train"]) / 7)
    interval = 99 if boundary.endswith("sparse") else 1
    stop = dict(first=1, tail=count, second_first=count + 1, last=2 * count, tail_sparse=1, last_sparse=2)[boundary]
    store = RunCheckpointStore(tmp_path / "progress", component="JointTemporalField", node_id="joint",
                               execution_fingerprint="a" * 64, run_id="source")
    calls = []
    def persist(value):
        progress = value["progress"]
        store.save({"state": value}, completed_epoch=progress["completed_epoch"],
                   completed_batches=progress["completed_batches"])
        calls.append(True)
        if len(calls) == stop:
            raise OSError("test joint batch committed")
    with pytest.raises(OSError, match="joint batch committed"):
        fit(checkpoint_interval_batches=interval, on_batch=persist, on_epoch=lambda _: None)
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in store.root.iterdir()}
    saved, status = store.load(store.root)
    assert saved is not None, status
    state = saved["state"]
    monkeypatch.setattr(PODReducer, "fit", lambda *a, **k: pytest.fail("recovery must not fit POD"))
    rng = torch.get_rng_state().clone()
    carried, final = [], []
    actual = fit(resume=state, checkpoint_interval_batches=interval, on_batch=lambda _: None,
                 on_epoch=final.append, on_resume=carried.append)
    assert actual.resumed_from_epoch == state["progress"]["completed_epoch"]
    assert actual.resumed_from_batch == state["progress"]["completed_batches"]
    assert actual.history == baseline.history and actual.best_epoch == baseline.best_epoch
    assert actual.pod_report == baseline.pod_report
    assert all(torch.equal(v, actual.model.state_dict()[k]) for k, v in baseline.model.state_dict().items())
    assert len(carried) == 1 and carried[0] is not state
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in store.root.iterdir()}
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("terminal must not update"))
    completed = fit(resume=final[-1], checkpoint_interval_batches=interval, on_batch=lambda _: pytest.fail("terminal batch"),
                    on_epoch=lambda _: pytest.fail("terminal epoch"))
    assert completed.history == baseline.history and completed.pod_report == baseline.pod_report
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("fault", ["schema", "inner_schema", "initial", "pod", "scale", "step", "moment",
                                    "cursor", "order", "loss", "best", "source", "interval", "no_opt_in"])
def test_bad_partial_state_rejected_before_updates(tmp_path, monkeypatch, fault):
    data, params = setup(tmp_path)
    saved = []
    def stop(value):
        saved.append(value)
        raise OSError("saved")
    with pytest.raises(OSError, match="saved"):
        fit_joint_temporal(data, params, training_id="ordinary-joint", checkpoint_interval_batches=1,
                           on_batch=stop, on_epoch=lambda _: None)
    state, progress = saved[0], saved[0]["progress"]
    if fault == "schema":
        state["schema"] = "joint-temporal-epoch-v1"
    elif fault == "inner_schema":
        progress["schema"] = "joint-candidate-batch-v1"
    elif fault == "initial":
        state["initial_state"]["residual_decoder.2.weight"].add_(1)
    elif fault == "pod":
        state["projection"]["state_dict"]["field_mean"].add_(1)
    elif fault == "scale":
        progress["model_state_dict"]["field_scale"].add_(1)
    elif fault in {"step", "moment"}:
        states = progress["optimizer_state_dict"]["state"]
        last = states[max(states)]
        if fault == "step":
            last["step"].add_(1)
        else:
            last["exp_avg_sq"].fill_(-1)
    elif fault == "cursor":
        progress["batch_progress"]["cursor"] += 1
    elif fault == "order":
        progress["batch_progress"]["permutation"] = progress["batch_progress"]["permutation"].flip(0)
    elif fault == "loss":
        progress["batch_progress"]["train_total"] = float("nan")
    elif fault == "best":
        progress["best_epoch"] = 1
    elif fault == "source":
        state["context"]["source_identity"] = "wrong"
    elif fault == "interval":
        progress["checkpoint_interval_batches"] = 2
    monkeypatch.setattr(PODReducer, "fit", lambda *a, **k: pytest.fail("bad state must not fit POD"))
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("bad state must not update"))
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        fit_joint_temporal(data, params, training_id="ordinary-joint", resume=state,
            **({} if fault == "no_opt_in" else dict(checkpoint_interval_batches=1,
                                                  on_batch=lambda _: None, on_epoch=lambda _: None)))
    assert torch.equal(rng, torch.get_rng_state())


def test_default_epoch_recovery_with_two_epoch_budget(tmp_path, monkeypatch):
    from tests.training.test_joint_resume import test_exact_recovery_without_pod_fit

    data, params = setup(tmp_path)
    saved = []
    full = fit_joint_temporal(data, params, training_id="order-a", on_epoch=saved.append)
    test_exact_recovery_without_pod_fit((data, params, full, saved), monkeypatch)


@pytest.mark.parametrize("options", [dict(checkpoint_interval_batches=True), dict(checkpoint_interval_batches=-1),
                                     dict(checkpoint_interval_batches=1),
                                     dict(checkpoint_interval_batches=1, on_batch=lambda _: None),
                                     dict(on_batch=lambda _: None)])
def test_invalid_options_rejected_before_projection(tmp_path, monkeypatch, options):
    data, params = setup(tmp_path)
    monkeypatch.setattr(PODReducer, "fit", lambda *a, **k: pytest.fail("invalid options must not fit POD"))
    with pytest.raises(ValueError):
        fit_joint_temporal(data, params, training_id="ordinary-joint", **options)


def test_cancel_after_complete_update_has_recoverable_progress(tmp_path, monkeypatch):
    data, params = setup(tmp_path)
    saved = []
    def cancel(point):
        if point == "joint_train_batch_complete":
            assert len(saved) == 1
            raise RuntimeError("test joint cancel")
    expected = fit_joint_temporal(data, params)
    rng = torch.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="test joint cancel"):
        fit_joint_temporal(data, params, training_id="ordinary-joint", checkpoint_interval_batches=1,
                           on_batch=saved.append, on_epoch=lambda _: pytest.fail("epoch not finished"), check=cancel)
    monkeypatch.setattr(PODReducer, "fit", lambda *a, **k: pytest.fail("must not refit"))
    result = fit_joint_temporal(data, params, training_id="ordinary-joint", resume=saved[0],
                               checkpoint_interval_batches=1, on_batch=lambda _: None, on_epoch=lambda _: None)
    assert result.history == expected.history and result.pod_report == expected.pod_report
    assert all(torch.equal(v, result.model.state_dict()[k]) for k, v in expected.model.state_dict().items())
    assert torch.equal(rng, torch.get_rng_state())
