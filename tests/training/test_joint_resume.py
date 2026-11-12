"""Joint recovery keeps both Adam branches and original initialization evidence."""

from copy import deepcopy

import pytest
import torch

from dsnnml.training.joint_temporal import fit_joint_temporal
from tests.training.test_temporal_field_training import dataset


@pytest.fixture
def trained(tmp_path):
    data = dataset(tmp_path)
    params = {"field_variables": ["pressure"], "point_ids": ["a", "b", "c"], "sequence_length": 3,
              "hidden_dims": [4, 3], "decoder_hidden": 4, "n_modes": 2, "epochs": 3, "batch_size": 7, "dropout": .2}
    saved = []
    full = fit_joint_temporal(data, params, training_id="order-a", on_epoch=saved.append)
    return data, params, full, saved


def test_exact_recovery_without_pod_fit(trained, monkeypatch):
    from dsnnml.models.reduction import PODReducer

    data, params, full, saved = trained

    def forbidden(*args, **kwargs):
        pytest.fail("POD must not be fitted on recovery")

    monkeypatch.setattr(PODReducer, "fit", forbidden)
    rng = torch.get_rng_state().clone()
    for state in (saved[0], saved[-1]):
        events, carried = [], []
        result = fit_joint_temporal(data, params, training_id="order-a", resume=state,
                                    check=events.append, on_resume=carried.append)
        assert result.history == full.history and result.best_epoch == full.best_epoch
        assert result.pod_report == full.pod_report
        assert result.resumed_from_epoch == state["progress"]["completed_epoch"]
        assert len(carried) == 1
        if state is saved[-1]:
            assert "joint_train_batch" not in events
        for name, value in full.model.state_dict().items():
            torch.testing.assert_close(value, result.model.state_dict()[name], rtol=0, atol=0)
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("problem", ["schema", "order", "data", "rank", "pod", "scale", "initial", "decoder",
    "adam_decoder", "step_decoder", "best", "sampler", "rng", "extra", "history"])
def test_joint_recovery_rejects_invalid_state(trained, problem):
    data, params, _, snapshots = trained
    state = deepcopy(snapshots[0])
    progress = state["progress"]
    if problem == "schema":
        state["schema"] = "temporal-ordinary-epoch-v1"
    elif problem in {"order", "data"}:
        state["context"]["training_id" if problem == "order" else "source_identity"] = "other"
    elif problem == "rank":
        state["projection"]["n_modes"] = 3
    elif problem == "pod":
        state["projection"]["state_dict"]["field_mean"].add_(1)
    elif problem == "scale":
        progress["model_state_dict"]["field_scale"].add_(1)
    elif problem == "initial":
        state["initial_state"]["residual_decoder.2.weight"].add_(1)
    elif problem == "decoder":
        progress["best_state_dict"]["residual_decoder.2.weight"].fill_(float("nan"))
    elif problem in {"adam_decoder", "step_decoder"}:
        last = max(progress["optimizer_state_dict"]["state"])
        adam = progress["optimizer_state_dict"]["state"][last]
        if problem == "adam_decoder":
            adam["exp_avg_sq"].fill_(-1)
        else:
            adam["step"].add_(1)
    elif problem == "best":
        progress["best_epoch"] = 2
    elif problem == "sampler":
        progress["sampler_state"] = torch.Generator().manual_seed(99).get_state()
    elif problem == "rng":
        progress["torch_rng_state"] = torch.zeros(1)
    elif problem == "history":
        progress["history"][0]["val_loss"] = -1
    else:
        state["extra"] = True
    rng = torch.get_rng_state().clone()
    with pytest.raises(ValueError):
        fit_joint_temporal(data, params, training_id="order-a", resume=state)
    assert torch.equal(rng, torch.get_rng_state())
