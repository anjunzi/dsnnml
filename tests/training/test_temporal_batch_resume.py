"""Minimal same-grid CPU disk roundtrip against the unchanged epoch path."""

import hashlib
import math
from dataclasses import replace

import numpy as np
import pytest
import torch

from dsnnml.training.resume_checkpoint import RunCheckpointStore
from dsnnml.training.temporal_candidate import fit_temporal_candidate
from dsnnml.training.temporal_candidate_identity import temporal_training_evidence
from dsnnml.training.temporal_field_training import (
    prepare_temporal_projection,
    train_temporal_coefficients,
)
from tests.training.test_temporal_field_training import dataset


def make_fit(tmp_path, kind, dropout=.2):
    data = dataset(tmp_path)
    projection = prepare_temporal_projection(data, n_modes=2)
    kwargs = dict(hidden_dims=[4, 4], dropout=dropout, epochs=2, batch_size=7, training_id="ordinary")
    if kind == "ordinary":
        def fit(**extra):
            return train_temporal_coefficients(data, projection, **kwargs, **extra)
    else:
        parent = train_temporal_coefficients(data, projection, **dict(kwargs, epochs=1))
        evidence = temporal_training_evidence(data)
        changed = replace(data, snapshots=data.snapshots + np.float32(.2))
        def fit(**extra):
            return fit_temporal_candidate(parent, evidence, changed, epochs=2, batch_size=7,
                                          candidate_id="candidate", **extra)
    return fit, math.ceil(len(data.plans["train"]) / 7)


@pytest.mark.parametrize("kind", ["ordinary", "candidate"])
@pytest.mark.parametrize("dropout", [0., .2])
@pytest.mark.parametrize("boundary", ["first", "tail", "second_first", "last", "tail_sparse", "last_sparse",
                                     "middle_sparse", "second_middle_sparse"])
def test_disk_batch_recovery_matches_default_path(tmp_path, kind, dropout, boundary):
    fit, count = make_fit(tmp_path, kind, dropout)
    baseline_epochs = []
    baseline = fit(on_epoch=baseline_epochs.append)
    interval = 3 if "middle_sparse" in boundary else 99 if boundary.endswith("sparse") else 1
    stop = {"first": 1, "tail": count, "second_first": count + 1, "last": 2 * count,
            "tail_sparse": 1, "last_sparse": 2, "middle_sparse": 1, "second_middle_sparse": 3}[boundary]
    store = RunCheckpointStore(tmp_path / "progress", component="LSTMBlackbox", node_id="network",
                               execution_fingerprint="a" * 64, run_id="source")
    calls = []

    def persist(value):
        store.save({"state": value}, completed_epoch=value["completed_epoch"],
                   completed_batches=value["completed_batches"])
        calls.append((value["completed_epoch"], value["completed_batches"]))
        if len(calls) == stop:
            raise OSError("test committed temporal batch")

    with pytest.raises(OSError, match="committed temporal batch"):
        fit(checkpoint_interval_batches=interval, on_batch=persist, on_epoch=lambda _: None)
    scheduled = [(epoch, batch) for epoch in range(2) for batch in range(1, count + 1)
                 if batch % interval == 0 or batch == count]
    assert calls == scheduled[:stop]
    before = {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in store.root.iterdir()}
    saved, status = store.load(store.root)
    assert saved is not None, status
    state = saved["state"]
    rng = torch.get_rng_state().clone()
    final = []
    actual = fit(resume=state, checkpoint_interval_batches=interval, on_batch=lambda _: None, on_epoch=final.append)
    assert actual.resumed_from_epoch == state["completed_epoch"]
    assert actual.resumed_from_batch == state["completed_batches"]
    assert actual.history == baseline.history and actual.best_epoch == baseline.best_epoch
    assert all(torch.equal(v, actual.model.state_dict()[k]) for k, v in baseline.model.state_dict().items())
    # Match the complete final training state, not just the selected best model.
    for key in ("model_state_dict", "best_state_dict", "optimizer_state_dict", "torch_rng_state", "sampler_state"):
        torch.testing.assert_close(final[-1][key], baseline_epochs[-1][key], rtol=0, atol=0)
    assert torch.equal(rng, torch.get_rng_state())
    assert before == {p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in store.root.iterdir()}

    def no_batches(point):
        assert not point.endswith("_batch")

    finished = fit(resume=final[-1], checkpoint_interval_batches=interval, on_batch=lambda _: None,
                   on_epoch=lambda _: pytest.fail("completed training must not add an epoch"), check=no_batches)
    assert finished.history == baseline.history and finished.resumed_from_batch == 0
    assert all(torch.equal(v, finished.model.state_dict()[k]) for k, v in baseline.model.state_dict().items())


def test_default_ordinary_epoch_recovery_remains_exact_with_two_epoch_budget(tmp_path, monkeypatch):
    from tests.training import test_temporal_ordinary_resume as original

    options = dict(original.options(), epochs=2)
    monkeypatch.setattr(original, "options", lambda: dict(options))
    data = dataset(tmp_path)
    projection = prepare_temporal_projection(data, n_modes=2)
    original.test_exact_recovery_and_final_epoch_without_refitting((data, projection), monkeypatch)


@pytest.mark.parametrize("change", [dict(checkpoint_interval_batches=True), dict(checkpoint_interval_batches=-1),
                                   dict(checkpoint_interval_batches=1),
                                   dict(checkpoint_interval_batches=1, on_batch=lambda _: None),
                                   dict(on_batch=lambda _: None)])
def test_invalid_batch_persistence_options_rejected_before_updates(tmp_path, monkeypatch, change):
    data = dataset(tmp_path)
    projection = prepare_temporal_projection(data, n_modes=2)
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("must reject before model update"))
    with pytest.raises(ValueError, match="temporal.*batch|temporal.*interval"):
        train_temporal_coefficients(data, projection, epochs=2, training_id="test", **change)
