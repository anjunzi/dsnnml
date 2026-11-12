"""Internal first-batch LSTM state contract; one tiny CPU optimizer update."""

import copy

import pytest
import torch

from dsnnml.training.blackbox_resume import capture, validate
from dsnnml.training.cnn_batch_progress import start_epoch
from tests.training.test_blackbox_exact_resume import setup


def state(root):
    model, train, validation, config = setup(root, dedicated=True)
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    progress = start_epoch(train.generator, len(train.dataset))
    x, y = (value[progress["permutation"][:4]] for value in train.dataset.tensors)
    loss = (model(x) - y).square().mean()
    loss.backward()
    optimizer.step()
    progress.update(cursor=4, train_total=loss.item())
    payload = {
        "completed_epoch": 0, "total_epochs": config.epochs, "history": [],
        "completed_batches": 1, "checkpoint_interval_batches": 1, "batch_progress": progress,
        "model_state_dict": copy.deepcopy(model.state_dict()), "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(), "best_epoch": -1, "best_val_loss": float("inf"),
        "best_metrics": None, "best_state_dict": None, "patience_left": config.early_stopping_patience,
        "exact_cpu_state": capture(config, (train, validation)),
    }
    return payload, model, optimizer, config, (train, validation)


def test_first_complete_batch_validates_without_installation(tmp_path):
    payload, model, optimizer, config, loaders = state(tmp_path)
    before, rng = copy.deepcopy(model.state_dict()), torch.get_rng_state().clone()
    generator = loaders[0].generator.get_state().clone()
    validate(payload, model, optimizer, config, loaders, batch_interval=1)
    assert torch.equal(rng, torch.get_rng_state())
    assert torch.equal(generator, loaders[0].generator.get_state())
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())


@pytest.mark.parametrize("fault", ["cursor", "count", "permutation", "loss", "step", "scheduler",
                                  "selection", "patience", "best_weights", "interval", "bool_interval", "no_opt_in"])
def test_invalid_first_batch_rejected_without_rng_change(tmp_path, fault):
    payload, model, optimizer, config, loaders = state(tmp_path)
    interval = 1
    if fault == "cursor":
        payload["batch_progress"]["cursor"] = 3
    elif fault == "count":
        payload["completed_batches"] = 2
    elif fault == "permutation":
        payload["batch_progress"]["permutation"] = payload["batch_progress"]["permutation"].flip(0)
    elif fault == "loss":
        payload["batch_progress"]["train_total"] = float("nan")
    elif fault == "step":
        next(iter(payload["optimizer_state_dict"]["state"].values()))["step"].add_(1)
    elif fault == "scheduler":
        payload["scheduler_state_dict"]["last_epoch"] = 1
    elif fault == "selection":
        payload["best_epoch"] = 0
    elif fault == "patience":
        payload["patience_left"] -= 1
    elif fault == "best_weights":
        payload["best_state_dict"] = copy.deepcopy(model.state_dict())
    elif fault == "interval":
        payload["checkpoint_interval_batches"] = 2
    elif fault == "bool_interval":
        payload["checkpoint_interval_batches"] = True
    else:
        interval = 0
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        validate(payload, model, optimizer, config, loaders, batch_interval=interval)
    assert torch.equal(rng, torch.get_rng_state())
