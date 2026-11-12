"""Strict non-exact epoch validation: two tiny CPU fits, no RNG contract."""
import copy

import pytest
import torch

from dsnnml.training.blackbox_resume import validate_epoch_state
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from dsnnml.training.trainer import Trainer
from tests.training.test_blackbox_exact_resume import setup


@pytest.fixture(scope="module", params=["cosine", "none"])
def epoch_payload(tmp_path_factory, request):
    root = tmp_path_factory.mktemp("ordinary-epoch")
    model, train, validation, config = setup(root)
    config.lr_scheduler = request.param

    class Store(RunCheckpointStore):
        def clear(self):
            self.saved, status = self.load(self.root)
            assert status == "restored"
            super().clear()

    store = Store(root / "progress", component="LSTMBlackbox", node_id="network",
                  execution_fingerprint="ordinary-epoch", run_id="fixture")
    Trainer(config).fit(model, train, validation, resume_store=store)
    assert "exact_cpu_state" not in store.saved
    return store.saved, request.param


@pytest.mark.parametrize("fault", [None, "weight_nan", "weight_inf", "best_nan", "dtype", "shape",
                                  "normalization", "moment_nan", "negative_variance", "step",
                                  "missing_moments", "history_nan", "history_lr", "metric_nan",
                                  "patience", "scheduler"])
def test_epoch_state_is_read_only_and_does_not_require_rng(tmp_path, epoch_payload, fault):
    saved, scheduler = epoch_payload
    payload = copy.deepcopy(saved)
    model, train, validation, config = setup(tmp_path)
    config.lr_scheduler = scheduler
    optimizer = torch.optim.AdamW(model.parameters(), lr=config.lr)
    if scheduler == "cosine":
        torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=config.epochs)
    state = payload["model_state_dict"]
    key = next(key for key, value in state.items() if value.is_floating_point())
    moments = next(iter(payload["optimizer_state_dict"]["state"].values()))
    if fault in {"weight_nan", "weight_inf"}:
        state[key].fill_(float("nan") if fault == "weight_nan" else float("inf"))
    elif fault == "best_nan":
        payload["best_state_dict"][key].fill_(float("nan"))
    elif fault == "dtype":
        state[key] = state[key].double()
    elif fault == "shape":
        state[key] = state[key].reshape(-1).repeat(2)
    elif fault == "normalization":
        state["input_std"].add_(1)
    elif fault == "moment_nan":
        moments["exp_avg"].fill_(float("nan"))
    elif fault == "negative_variance":
        moments["exp_avg_sq"].fill_(-1)
    elif fault == "step":
        moments["step"].add_(1)
    elif fault == "missing_moments":
        payload["optimizer_state_dict"]["state"] = {}
    elif fault == "history_nan":
        payload["history"][0]["train_loss"] = float("nan")
    elif fault == "history_lr":
        payload["history"][0]["lr"] *= 2
    elif fault == "metric_nan":
        payload["best_metrics"]["rmse"] = float("nan")
    elif fault == "patience":
        payload["patience_left"] -= 1
    elif fault == "scheduler":
        if scheduler == "cosine":
            payload["scheduler_state_dict"]["T_max"] += 1
        else:
            payload["scheduler_state_dict"] = {}
    before = copy.deepcopy(model.state_dict())
    optimizer_before = copy.deepcopy(optimizer.state_dict())
    rng = torch.get_rng_state().clone()
    if fault is None:
        validate_epoch_state(payload, model, optimizer, config, (train, validation))
    else:
        with pytest.raises(ValueError):
            validate_epoch_state(payload, model, optimizer, config, (train, validation))
    assert torch.equal(rng, torch.get_rng_state())
    assert all(torch.equal(value, before[key]) for key, value in model.state_dict().items())
    assert optimizer.state_dict() == optimizer_before
