"""Internal partial-epoch contract; tiny CPU tensors, no public training job."""

from copy import deepcopy

import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch

from dsnnml.service.anomaly_execution import _validate_epoch_state
from dsnnml.training.cnn_batch_progress import start_epoch


@pytest.fixture
def state():
    with torch.random.fork_rng():
        model = torch.nn.Linear(1, 1)
        optimizer = torch.optim.Adam(model.parameters(), lr=.001)
        optimizer.zero_grad()
        model(torch.ones(2, 1)).square().mean().backward()
        optimizer.step()
        generator = torch.Generator().manual_seed(42)
        progress = start_epoch(generator, 3)
        progress.update(cursor=2, train_total=.5)
        mean, scale = torch.zeros(1), torch.ones(1)
        payload = dict(completed_epoch=0, total_epochs=2, history=[],
            training_device_type="cpu", completed_batches=1, batch_progress=progress,
            data_loader_generator_state=generator.get_state(),
            normalization_mean=mean.clone(), normalization_scale=scale.clone(),
            model_state_dict=deepcopy(model.state_dict()), optimizer_state_dict=deepcopy(optimizer.state_dict()))
    parameters = dict(epochs=2, batch_size=2, lr=.001, checkpoint_interval_batches=1)
    return payload, model, optimizer, mean, scale, parameters


def test_first_batch_before_any_epoch_validates_without_mutation(state):
    before = torch.get_rng_state().clone()
    assert _validate_epoch_state(*state, train_count=3) == (0, [])
    assert torch.equal(before, torch.get_rng_state())


@pytest.mark.parametrize("fault", ["cursor", "count", "permutation", "rng", "loss", "adam",
                                  "missing", "no_opt_in", "gpu", "final_epoch"])
def test_invalid_partial_state_rejected(state, fault):
    payload, _, _, _, _, parameters = state
    if fault == "cursor":
        payload["batch_progress"]["cursor"] = 1
    elif fault == "count":
        payload["completed_batches"] = 2
    elif fault == "permutation":
        payload["batch_progress"]["permutation"] = torch.zeros(3, dtype=torch.int64)
    elif fault == "rng":
        payload["data_loader_generator_state"] = torch.Generator().manual_seed(9).get_state()
    elif fault == "loss":
        payload["batch_progress"]["train_total"] = float("nan")
    elif fault == "adam":
        next(iter(payload["optimizer_state_dict"]["state"].values()))["step"].add_(1)
    elif fault == "missing":
        del payload["batch_progress"]
    elif fault == "no_opt_in":
        del parameters["checkpoint_interval_batches"]
    elif fault == "gpu":
        payload["training_device_type"] = "cuda"
    else:
        payload["completed_epoch"] = 2
    before = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        _validate_epoch_state(*state, train_count=3)
    assert torch.equal(before, torch.get_rng_state())
