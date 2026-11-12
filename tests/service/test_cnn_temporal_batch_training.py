"""Frozen CNN feature-stage batch recovery; internal two-epoch CPU kernels."""

import math

import pytest
import torch

from dsnnml.service.cnn_temporal_stage import prepare_cnn_temporal_stage
from dsnnml.training.cnn_temporal_training import fit_cnn_temporal
from dsnnml.training.temporal_candidate_resume import cpu_copy
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import source as source  # noqa: F401
from tests.service.test_cnn_temporal_source import trained_source as trained_source  # noqa: F401
from tests.service.test_cnn_temporal_stage import case as case  # noqa: F401

OPTIONS = dict(epochs=2, batch_size=4, lr=.001, seed=31, hidden_dims=[4, 3], dropout=.2)


def fitter(case, dropout=.2):
    stage = prepare_cnn_temporal_stage(**case)
    frozen = cpu_copy(stage.encoder.state_dict())
    def fit(**extra):
        result = fit_cnn_temporal(stage, dict(OPTIONS, dropout=dropout), **extra)
        assert all(torch.equal(v, result.model.encoder.state_dict()[k]) for k, v in frozen.items())
        assert all(not module.training for module in result.model.encoder.modules())
        return result
    return stage, fit


@pytest.mark.parametrize("dropout", [0., .2])
@pytest.mark.parametrize("boundary", ["first", "tail", "second_first", "last", "tail_sparse", "last_sparse"])
def test_disk_batch_matches_default_with_frozen_encoder(case, tmp_path, monkeypatch, dropout, boundary):  # noqa: F811
    from tests.training import test_temporal_batch_resume as disk

    stage, fit = fitter(case, dropout)
    before = files(case["parent"])
    count = math.ceil(len(stage.data.target_indices["train"]) / OPTIONS["batch_size"])
    monkeypatch.setattr(disk, "make_fit", lambda *a, **k: (fit, count))
    disk.test_disk_batch_recovery_matches_default_path(tmp_path, "cnn-temporal", dropout, boundary)
    assert files(case["parent"]) == before


@pytest.mark.parametrize("fault", ["frozen_weight", "scale", "step", "moment", "order", "cursor", "loss",
                                    "schema", "identity", "best", "no_opt_in"])
def test_invalid_partial_preserves_encoder_and_rng(case, monkeypatch, fault):  # noqa: F811
    stage, fit = fitter(case)
    saved = []
    def stop(value):
        saved.append(value)
        raise OSError("test CNN temporal batch saved")
    with pytest.raises(OSError, match="batch saved"):
        fit(checkpoint_interval_batches=1, on_batch=stop, on_epoch=lambda _: None)
    value = saved[0]
    if fault == "frozen_weight":
        key = next(k for k, p in stage.encoder.named_parameters())
        value["model_state_dict"]["encoder." + key].add_(1)
    elif fault == "scale":
        value["model_state_dict"]["network.output_std"].add_(1)
    elif fault in {"step", "moment"}:
        state = next(iter(value["optimizer_state_dict"]["state"].values()))
        if fault == "step":
            state["step"].add_(1)
        else:
            state["exp_avg_sq"].fill_(-1)
    elif fault == "order":
        value["batch_progress"]["permutation"] = value["batch_progress"]["permutation"].flip(0)
    elif fault == "cursor":
        value["batch_progress"]["cursor"] += 1
    elif fault == "loss":
        value["batch_progress"]["train_total"] = float("nan")
    elif fault == "schema":
        value["schema"] = "temporal-ordinary-batch-v1"
    elif fault == "identity":
        value["context"]["feature_artifact_sha256"] = "wrong"
    elif fault == "best":
        value["best_state_dict"] = cpu_copy(value["model_state_dict"])
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("invalid state must not update"))
    before, rng = cpu_copy(stage.encoder.state_dict()), torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        fit(resume=value, **({} if fault == "no_opt_in" else dict(
            checkpoint_interval_batches=1, on_batch=lambda _: None, on_epoch=lambda _: None)))
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, stage.encoder.state_dict()[k]) for k, v in before.items())


def test_default_epoch_remains_exact_at_two_epochs(case, monkeypatch):  # noqa: F811
    _, fit = fitter(case)
    saved = []
    baseline = fit(on_epoch=saved.append)
    actual = fit(resume=saved[0])
    assert actual.history == baseline.history
    assert all(torch.equal(v, actual.model.state_dict()[k]) for k, v in baseline.model.state_dict().items())
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("terminal must not update"))
    assert fit(resume=saved[-1]).history == baseline.history
