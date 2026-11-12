"""Pure selection replay, no training or model construction."""

import copy

import pytest

from dsnnml.training.blackbox_resume import validate_batch_selection
from dsnnml.training.trainer import TrainerConfig


def fixture():
    config = TrainerConfig(epochs=2, lr_scheduler="none", early_stopping_patience=1,
                           early_stopping_min_delta=.1)
    history = [{"epoch": i, "val_loss": loss, "lr": config.lr, "val_r2": .5, "val_rmse": .3}
               for i, loss in enumerate([1., .95], 1)]
    payload = {"history": history, "best_epoch": 1, "best_val_loss": 1.,
               "patience_left": 0, "stopped_early": True, "best_metrics": {"r2": .5, "rmse": .3}}
    return payload, config


def test_improvement_below_min_delta_does_not_replace_best():
    payload, config = fixture()
    before = copy.deepcopy(payload)
    validate_batch_selection(payload, config)
    assert payload == before


@pytest.mark.parametrize("fault", ["best", "patience", "stop", "past_stop", "lr", "metric", "config"])
def test_inconsistent_selection_rejected(fault):
    payload, config = fixture()
    if fault == "best":
        payload.update(best_epoch=2, best_val_loss=.95)
    elif fault == "patience":
        payload["patience_left"] = 1
    elif fault == "stop":
        payload["stopped_early"] = False
    elif fault == "past_stop":
        payload["history"].append(dict(payload["history"][-1], epoch=3))
    elif fault == "lr":
        payload["history"][0]["lr"] *= .5
    elif fault == "metric":
        payload["best_metrics"]["r2"] += .1
    else:
        config.early_stopping_min_delta = float("nan")
    with pytest.raises(ValueError):
        validate_batch_selection(payload, config)
