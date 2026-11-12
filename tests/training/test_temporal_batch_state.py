"""Same-grid complete-update state; no public batch option is implied."""

from copy import deepcopy

import numpy as np
import pytest
import torch

from dsnnml.training.cnn_batch_progress import start_epoch
from dsnnml.training.temporal_candidate_resume import cpu_copy, parent_identity, validate_resume
from tests.service.test_temporal_snapshot import valid_payload  # noqa: F401
from tests.training.test_temporal_candidate import inputs


def prepared(root, payload, kind):
    parent, evidence, data = inputs(root, payload)
    model = deepcopy(parent.model)
    optimizer = torch.optim.Adam(model.network.parameters(), lr=.001)
    context = {"parent_identity": parent_identity(parent, evidence), "device": "cpu",
               "budget": {"epochs": 2, "batch_size": 7, "lr": .001, "seed": 42}}
    generator = torch.Generator().manual_seed(42)
    plan = data.plans["train"]
    progress = start_epoch(generator, len(plan))
    with torch.no_grad():
        coefficients = model.pod.encode(torch.from_numpy(np.array(data.flat_fields, copy=True)))
    pairs = [plan[i] for i in progress["permutation"][:7].tolist()]
    x = torch.stack([coefficients[window] for window, _ in pairs])
    y = torch.stack([coefficients[target] for _, target in pairs])
    model.train()
    scale = model.network.output_std
    loss = torch.nn.functional.mse_loss(model.predict_coefficients(x) / scale, y / scale)
    loss.backward()
    optimizer.step()
    progress.update(cursor=len(pairs), train_total=float(loss.detach()) * len(pairs))
    state = cpu_copy({"schema": f"temporal-{kind}-batch-v1", "context": context, "completed_epoch": 0,
                     "history": [], "best_epoch": 0, "model_state_dict": model.state_dict(), "best_state_dict": None,
                     "optimizer_state_dict": optimizer.state_dict(), "torch_rng_state": torch.get_rng_state(),
                     "sampler_state": generator.get_state(), "cuda_rng_state": None,
                     "checkpoint_interval_batches": 1, "completed_batches": 1, "batch_progress": progress})
    return model, optimizer, context, len(plan), state


@pytest.mark.parametrize("kind", ["ordinary", "candidate"])
def test_first_completed_update_validates_without_installation(tmp_path, valid_payload, kind):  # noqa: F811
    model, optimizer, context, count, state = prepared(tmp_path, valid_payload, kind)
    before, rng = cpu_copy(model.state_dict()), torch.get_rng_state().clone()
    validate_resume(state, model, optimizer, context, count, torch.device("cpu"), check=lambda _: None,
                    expected_schema=f"temporal-{kind}-epoch-v1", batch_interval=1)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())


@pytest.mark.parametrize("problem", ["interval", "cursor", "count", "loss", "order", "rng", "best", "frozen",
                                    "step", "moment", "epoch", "sampler", "extra", "no_opt_in"])
def test_partial_state_rejected_before_install(tmp_path, valid_payload, problem):  # noqa: F811
    model, optimizer, context, count, state = prepared(tmp_path, valid_payload, "candidate")
    if problem == "interval":
        state["checkpoint_interval_batches"] = True
    elif problem == "cursor":
        state["batch_progress"]["cursor"] = 1
    elif problem == "count":
        state["completed_batches"] = 2
    elif problem == "loss":
        state["batch_progress"]["train_total"] = float("nan")
    elif problem == "order":
        state["batch_progress"]["permutation"] = state["batch_progress"]["permutation"].flip(0)
    elif problem == "rng":
        state["torch_rng_state"] = torch.zeros(1)
    elif problem == "best":
        state["best_state_dict"] = cpu_copy(state["model_state_dict"])
    elif problem == "frozen":
        state["model_state_dict"]["pod.field_mean"].add_(1)
    elif problem == "step":
        state["optimizer_state_dict"]["state"][0]["step"].add_(1)
    elif problem == "moment":
        state["optimizer_state_dict"]["state"][0]["exp_avg_sq"].fill_(-1)
    elif problem == "epoch":
        state["completed_epoch"] = 2
    elif problem == "sampler":
        state["sampler_state"] = torch.Generator().manual_seed(0).get_state()
    elif problem == "extra":
        state["extra"] = True
    before, rng = cpu_copy(model.state_dict()), torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        validate_resume(state, model, optimizer, context, count, torch.device("cpu"), check=lambda _: None,
                        batch_interval=0 if problem == "no_opt_in" else 1)
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(v, before[k]) for k, v in model.state_dict().items())
