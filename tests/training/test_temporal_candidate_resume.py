from copy import deepcopy

import pytest
import torch

from dsnnml.training.temporal_candidate import fit_temporal_candidate
from tests.service.test_temporal_snapshot import valid_payload  # noqa: F401
from tests.training.test_temporal_candidate import inputs


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
@pytest.mark.parametrize("dropout", [0.0, 0.2])
def test_complete_epoch_recovery_matches_uninterrupted(tmp_path, valid_payload, device, dropout):  # noqa: F811
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    parent, evidence, data = inputs(tmp_path, valid_payload)
    if dropout:
        from dsnnml.training.temporal_candidate_identity import temporal_training_evidence
        from dsnnml.training.temporal_field_training import fit_temporal_field
        from tests.training.test_temporal_field_training import dataset

        original = dataset(tmp_path)
        parent = fit_temporal_field(original, n_modes=2, hidden_dims=[4, 4], epochs=1, dropout=dropout)
        evidence = temporal_training_evidence(original)
    kwargs = {"epochs": 3, "batch_size": 7, "candidate_id": "candidate-a", "device": device}
    snapshots = []
    full = fit_temporal_candidate(parent, evidence, data, **kwargs, on_epoch=snapshots.append)
    before = torch.get_rng_state().clone()
    cuda_before = torch.cuda.get_rng_state(device).clone() if device.startswith("cuda") else None
    resumed = fit_temporal_candidate(parent, evidence, data, **kwargs, resume=snapshots[0])
    assert resumed.resumed_from_epoch == 1 and resumed.history == full.history
    assert resumed.best_epoch == full.best_epoch
    for key, value in full.model.state_dict().items():
        torch.testing.assert_close(value, resumed.model.state_dict()[key], rtol=0, atol=0)
    assert torch.equal(before, torch.get_rng_state())
    if cuda_before is not None:
        assert torch.equal(cuda_before, torch.cuda.get_rng_state(device))

    def no_batch(point):
        assert not point.endswith("_batch")

    final = fit_temporal_candidate(parent, evidence, data, **kwargs, resume=snapshots[-1], check=no_batch)
    assert final.resumed_from_epoch == 3 and final.history == full.history
    for key, value in full.model.state_dict().items():
        torch.testing.assert_close(value, final.model.state_dict()[key], rtol=0, atol=0)


@pytest.mark.parametrize("mutation", ["candidate", "parent", "data", "budget", "device", "epoch", "best",
    "history", "model", "frozen", "adam", "moment", "step", "rng", "sampler", "cuda", "extra"])
def test_malformed_epoch_rejected_without_parent_or_rng_mutation(tmp_path, valid_payload, mutation):  # noqa: F811
    parent, evidence, data = inputs(tmp_path, valid_payload)
    kwargs = {"epochs": 2, "batch_size": 7, "candidate_id": "candidate-a"}
    snapshots = []
    fit_temporal_candidate(parent, evidence, data, **kwargs, on_epoch=snapshots.append)
    state = deepcopy(snapshots[0])
    if mutation in {"candidate", "parent", "data", "budget", "device"}:
        key = {"candidate": "candidate_id", "parent": "parent_identity", "data": "dataset_fingerprint",
               "budget": "budget", "device": "device"}[mutation]
        state["context"][key] = "other"
    elif mutation == "epoch":
        state["completed_epoch"] = True
    elif mutation == "best":
        state["best_epoch"] = 2
    elif mutation == "history":
        state["history"][0]["val_loss"] = float("nan")
    elif mutation == "model":
        state["model_state_dict"].pop(next(iter(state["model_state_dict"])))
    elif mutation == "frozen":
        state["model_state_dict"]["pod.field_mean"].add_(1)
    elif mutation == "adam":
        state["optimizer_state_dict"]["param_groups"][0]["lr"] = 0.5
    elif mutation == "moment":
        state["optimizer_state_dict"]["state"][0]["exp_avg_sq"].fill_(-1)
    elif mutation == "step":
        state["optimizer_state_dict"]["state"][0]["step"].add_(1)
    elif mutation == "rng":
        state["torch_rng_state"] = torch.zeros(1)
    elif mutation == "sampler":
        state["sampler_state"] = torch.Generator().manual_seed(0).get_state()
    elif mutation == "cuda":
        state["cuda_rng_state"] = torch.get_rng_state()
    else:
        state["extra"] = True
    before = torch.get_rng_state().clone()
    model = {k: v.clone() for k, v in parent.model.state_dict().items()}
    with pytest.raises(ValueError):
        fit_temporal_candidate(parent, evidence, data, **kwargs, resume=state)
    assert torch.equal(before, torch.get_rng_state())
    for key, value in model.items():
        torch.testing.assert_close(parent.model.state_dict()[key], value, rtol=0, atol=0)


def test_callback_failure_preserves_complete_epoch_for_retry(tmp_path, valid_payload):  # noqa: F811
    parent, evidence, data = inputs(tmp_path, valid_payload)
    saved = []

    def persist_then_stop(payload):
        saved.append(payload)
        raise RuntimeError("worker stopped after durable epoch")

    kwargs = {"epochs": 2, "candidate_id": "candidate-a"}
    with pytest.raises(RuntimeError, match="durable epoch"):
        fit_temporal_candidate(parent, evidence, data, **kwargs, on_epoch=persist_then_stop)
    assert saved[0]["completed_epoch"] == 1
    resumed = fit_temporal_candidate(parent, evidence, data, **kwargs, resume=saved[0])
    full = fit_temporal_candidate(parent, evidence, data, **kwargs)
    assert resumed.history == full.history
