from dataclasses import replace

import numpy as np
import pytest
import torch

from dsnnml.service.temporal_snapshot import validate_temporal_snapshot
from dsnnml.training.temporal_candidate import fit_temporal_candidate
from tests.service.test_temporal_snapshot import FP, valid_payload  # noqa: F401
from tests.training.test_temporal_field_training import dataset


def inputs(tmp_path, payload):
    parent = validate_temporal_snapshot(payload, node_id="lstm", execution_fingerprint=FP)
    data = dataset(tmp_path)
    return parent, payload["training_evidence"], replace(data, snapshots=data.snapshots + np.float32(0.2))


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_inherits_network_but_not_optimizer_and_freezes_pod_scales(tmp_path, valid_payload, monkeypatch, device):  # noqa: F811
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    parent, evidence, data = inputs(tmp_path, valid_payload)
    before = {k: v.clone() for k, v in parent.model.state_dict().items()}
    rng = torch.get_rng_state().clone()
    original = torch.optim.Adam
    observed = []

    def adam(parameters, **kwargs):
        values = list(parameters)
        for actual, expected in zip(values, parent.model.network.parameters()):
            torch.testing.assert_close(actual.cpu(), expected, rtol=0, atol=0)
        result = original(values, **kwargs)
        assert not result.state
        observed.append(result)
        return result

    monkeypatch.setattr(torch.optim, "Adam", adam)
    monkeypatch.setattr(type(parent.model.pod), "fit", lambda *a, **kw: pytest.fail("POD refit"))
    result = fit_temporal_candidate(parent, evidence, data, epochs=2, batch_size=7, device=device)
    assert len(observed) == 1 and len(result.history) == 2
    assert result.best_epoch == min(range(2), key=lambda i: result.history[i]["val_loss"]) + 1
    assert result.normalization_policy == "frozen_parent_pod_coefficient_normalization"
    assert any(not torch.equal(before[k], v) for k, v in result.model.state_dict().items() if "weight" in k)
    for key, value in before.items():
        torch.testing.assert_close(parent.model.state_dict()[key], value, rtol=0, atol=0)
        if key.startswith("pod.") or key.endswith(("_mean", "_std")):
            torch.testing.assert_close(result.model.state_dict()[key], value, rtol=0, atol=0)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(np.isfinite(row["train_loss"]) and np.isfinite(row["val_loss"]) for row in result.history)


def test_holdout_changes_do_not_affect_learning(tmp_path, valid_payload):  # noqa: F811
    parent, evidence, data = inputs(tmp_path, valid_payload)
    a = fit_temporal_candidate(parent, evidence, data, epochs=2)
    changed = data.snapshots.copy()
    changed[data.plans["test"].start:] += 100
    b = fit_temporal_candidate(parent, evidence, replace(data, snapshots=changed), epochs=2)
    assert a.history == b.history and a.best_epoch == b.best_epoch
    for key, value in a.model.state_dict().items():
        torch.testing.assert_close(value, b.model.state_dict()[key], rtol=0, atol=0)


@pytest.mark.parametrize("problem", ["same", "test_only", "time_origin_only", "axes", "interval", "window",
                                     "epochs", "batch", "lr", "budget", "basis", "scale"])
def test_rejection_before_optimizer_creation(tmp_path, valid_payload, monkeypatch, problem):  # noqa: F811
    import dsnnml.training.temporal_candidate as module

    parent, evidence, data = inputs(tmp_path, valid_payload)
    kwargs = {}
    if problem in {"same", "test_only", "time_origin_only"}:
        data = dataset(tmp_path)
        if problem == "test_only":
            fields = data.snapshots.copy()
            fields[-1] += 1
            data = replace(data, snapshots=fields)
        elif problem == "time_origin_only":
            data = replace(data, times=data.times + 100)
    elif problem == "axes":
        data = replace(data, point_ids=("b", "a", "c"))
    elif problem == "interval":
        data = replace(data, times=data.times * 2)
    elif problem == "window":
        data = replace(data, plans={name: replace(plan, sequence_length=2) for name, plan in data.plans.items()})
    elif problem == "epochs":
        kwargs["epochs"] = 257
    elif problem == "batch":
        kwargs["batch_size"] = 1025
    elif problem == "lr":
        kwargs["lr"] = 2
    elif problem == "budget":
        monkeypatch.setattr(module, "MAX_ACTIVATION_ELEMENTS", 1)
    elif problem == "basis":
        parent.model.pod.basis.add_(1)
    else:
        parent.model.network.output_std.zero_()
    monkeypatch.setattr(torch.optim, "Adam", lambda *a, **kw: pytest.fail("optimizer created"))
    with pytest.raises(ValueError):
        fit_temporal_candidate(parent, evidence, data, **kwargs)


def test_cancellation_restores_rng_and_parent(tmp_path, valid_payload):  # noqa: F811
    parent, evidence, data = inputs(tmp_path, valid_payload)
    rng = torch.get_rng_state().clone()
    before = {k: v.clone() for k, v in parent.model.state_dict().items()}

    def cancel(point):
        if point == "temporal_candidate_epoch_complete":
            raise RuntimeError("stop")

    with pytest.raises(RuntimeError, match="stop"):
        fit_temporal_candidate(parent, evidence, data, check=cancel)
    assert torch.equal(rng, torch.get_rng_state())
    for key, value in before.items():
        torch.testing.assert_close(parent.model.state_dict()[key], value, rtol=0, atol=0)
