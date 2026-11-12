"""Shared-Adam Joint candidate complete-update recovery, bounded CPU only."""

import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from dsnnml.domain.joint_temporal import validate_joint_parameters
from dsnnml.training.joint_candidate import fit_joint_candidate
from dsnnml.training.joint_candidate_identity import joint_training_evidence
from dsnnml.training.joint_temporal import fit_joint_temporal
from dsnnml.training.temporal_candidate_resume import cpu_copy
from tests.training.test_temporal_field_training import dataset


def make_fit(tmp_path, dropout=.2):
    data = dataset(tmp_path)
    parameters = dict(field_variables=["pressure"], point_ids=["a", "b", "c"], sequence_length=3,
                      n_modes=2, hidden_dims=[4, 3], decoder_hidden=4, dropout=dropout, epochs=1, batch_size=7)
    parent = fit_joint_temporal(data, parameters)
    before = cpu_copy(parent.model.state_dict())
    evidence = joint_training_evidence(data)
    changed = replace(data, snapshots=data.snapshots + np.float32(.2))

    def fit(**extra):
        try:
            return fit_joint_candidate(parent, evidence, changed, epochs=2, batch_size=7,
                                       candidate_id="joint-candidate", **extra)
        finally:
            assert all(torch.equal(v, parent.model.state_dict()[k]) for k, v in before.items())

    return fit, math.ceil(len(data.plans["train"]) / 7)


@pytest.mark.parametrize("dropout", [0., .2])
@pytest.mark.parametrize("boundary", ["first", "tail", "second_first", "last", "tail_sparse", "last_sparse"])
def test_disk_joint_batch_matches_default(tmp_path, monkeypatch, dropout, boundary):
    from tests.training import test_temporal_batch_resume as disk

    # Reuse disk fault boundaries and byte-preservation assertions, not its fitter.
    monkeypatch.setattr(disk, "make_fit", lambda path, kind, dropout: make_fit(path, dropout))
    disk.test_disk_batch_recovery_matches_default_path(tmp_path, "joint-candidate", dropout, boundary)


@pytest.mark.parametrize("fault", ["schema", "interval", "cursor", "order", "loss", "epoch", "best",
                                    "decoder_step", "decoder_moment", "field_scale", "parent", "no_opt_in"])
def test_bad_joint_batch_cannot_update_either_network(tmp_path, monkeypatch, fault):
    fit, _ = make_fit(tmp_path)
    saved = []

    def stop(value):
        saved.append(value)
        raise OSError("test joint batch saved")

    with pytest.raises(OSError, match="joint batch saved"):
        fit(checkpoint_interval_batches=1, on_batch=stop, on_epoch=lambda _: None)
    state = saved[0]
    assert state["schema"] == "joint-candidate-batch-v1"
    if fault == "schema":
        state["schema"] = "temporal-candidate-batch-v1"
    elif fault == "interval":
        state["checkpoint_interval_batches"] = 2
    elif fault == "cursor":
        state["batch_progress"]["cursor"] += 1
    elif fault == "order":
        state["batch_progress"]["permutation"] = state["batch_progress"]["permutation"].flip(0)
    elif fault == "loss":
        state["batch_progress"]["train_total"] = float("nan")
    elif fault == "epoch":
        state["completed_epoch"] = 2
    elif fault == "best":
        state["best_state_dict"] = cpu_copy(state["model_state_dict"])
    elif fault.startswith("decoder_"):
        states = state["optimizer_state_dict"]["state"]
        last = states[max(states)]
        if fault == "decoder_step":
            last["step"].add_(1)
        else:
            last["exp_avg_sq"].fill_(-1)
    elif fault == "field_scale":
        state["model_state_dict"]["field_scale"].add_(1)
    elif fault == "parent":
        state["context"]["parent_identity"] = "wrong"
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("bad batch must not update"))
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        fit(resume=state, **({} if fault == "no_opt_in" else dict(
            checkpoint_interval_batches=1, on_batch=lambda _: None, on_epoch=lambda _: None)))
    assert torch.equal(rng, torch.get_rng_state())


def test_epoch_schema_and_terminal_recovery_still_exact(tmp_path, monkeypatch):
    fit, _ = make_fit(tmp_path)
    saved = []
    expected = fit(on_epoch=saved.append)
    assert all(s["schema"] == "joint-candidate-epoch-v1" for s in saved)
    actual = fit(resume=saved[0])
    assert actual.history == expected.history and actual.parameter_update_l2 == expected.parameter_update_l2
    assert all(torch.equal(v, actual.model.state_dict()[k]) for k, v in expected.model.state_dict().items())
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("terminal state must not update"))
    final = fit(resume=saved[-1])
    assert final.history == expected.history


@pytest.mark.parametrize("interval", [True, -1, "1", 1.5])
def test_public_joint_interval_rejects_invalid_values(interval):
    with pytest.raises(ValueError, match="checkpoint_interval_batches"):
        validate_joint_parameters({"checkpoint_interval_batches": interval})


@pytest.mark.parametrize("options", [dict(checkpoint_interval_batches=True), dict(checkpoint_interval_batches=-1),
                                     dict(checkpoint_interval_batches=1),
                                     dict(checkpoint_interval_batches=1, on_batch=lambda _: None),
                                     dict(on_batch=lambda _: None)])
def test_invalid_persistence_options_do_not_update(tmp_path, monkeypatch, options):
    fit, _ = make_fit(tmp_path)
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("invalid options must not update"))
    with pytest.raises(ValueError):
        fit(**options)


def test_cancel_after_saved_complete_batch_recovers_update_norms(tmp_path):
    fit, _ = make_fit(tmp_path)
    baseline = fit()
    saved = []

    def cancel(point):
        if point == "joint_candidate_train_batch_complete":
            assert len(saved) == 1
            raise RuntimeError("test cancel after complete update")

    rng = torch.get_rng_state().clone()
    with pytest.raises(RuntimeError, match="cancel after complete update"):
        fit(checkpoint_interval_batches=1, on_batch=saved.append,
            on_epoch=lambda _: pytest.fail("not yet a complete epoch"), check=cancel)
    actual = fit(resume=saved[0], checkpoint_interval_batches=1, on_batch=lambda _: None, on_epoch=lambda _: None)
    assert actual.parameter_update_l2 == baseline.parameter_update_l2
    assert all(value > 0 for value in actual.parameter_update_l2.values())
    assert torch.equal(rng, torch.get_rng_state())
