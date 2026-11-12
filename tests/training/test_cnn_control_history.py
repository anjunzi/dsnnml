"""Synthetic epoch/Adam records only: no fit, backward or optimizer step."""

from copy import deepcopy

import pytest
import torch

from dsnnml.service.cnn_execution import _validate_epoch_state
from dsnnml.training.cnn_control_history import validate_control_history
from dsnnml.training.control_checkpoint import encode_control_checkpoint
from tests.training.test_control_checkpoint import identity
from tests.training.test_parameter_control import control


def fixture(epoch=4, fallback="stop"):
    initial = control(fallback=fallback)
    state = initial
    history = []
    for number in range(1, epoch + 1):
        before = state.current
        outcome = "not_due"
        if number >= 3 and number < initial.epochs and number % 2 == 1:
            state, outcome = state.decide(owner="controller", run_status="running", completed_epoch=number,
                                          proposed_lr=.02 if fallback == "stop" else None)
        history.append(dict(epoch=number, train_loss=1., val_loss=1. / number, lr=before,
                            lr_next=state.current, control_outcome=outcome))
    model = torch.nn.Linear(1, 1)
    optimizer = torch.optim.Adam(model.parameters(), lr=initial.current)
    saved = deepcopy(optimizer.state_dict())
    saved["param_groups"][0]["lr"] = state.current
    for key, param in zip(saved["param_groups"][0]["params"], model.parameters()):
        saved["state"][key] = dict(step=torch.tensor(float(epoch)), exp_avg=torch.zeros_like(param),
                                   exp_avg_sq=torch.zeros_like(param))
    params = dict(epochs=initial.epochs, lr=initial.current, batch_size=1)
    payload = dict(schema_version="1.0", kind="training", component="CNNFieldEncoder", node_id="cnn",
        execution_fingerprint="a" * 64, completed_epoch=epoch, total_epochs=initial.epochs,
        training_contract="cnn-controlled-epoch-v1", training_fingerprint="b" * 64, dataset_sha256="c" * 64,
        training_device_type="cpu", training_device_index=None, parameters=params,
        model_state_dict=deepcopy(model.state_dict()), best_state_dict=deepcopy(model.state_dict()),
        optimizer_state_dict=saved, best_epoch=epoch, best_val_loss=1. / epoch, history=history,
        torch_rng_state=torch.get_rng_state(), cuda_rng_state=None,
        data_loader_generator_state=torch.Generator().get_state(), control_decision=None,
        control_snapshot=encode_control_checkpoint(state, initial, identity(), completed_epoch=epoch).decode("utf-8"))
    return payload, initial, model, optimizer, params


def validate(args, controlled=True):
    payload, initial, model, optimizer, params = args
    kwargs = dict(control_initial=initial, control_identity=identity()) if controlled else {}
    return _validate_epoch_state(payload, model, optimizer, {}, params, 1, torch.device("cpu"), **kwargs)


@pytest.mark.parametrize("epoch", [1, 2, 3, 4, 8])
@pytest.mark.parametrize("fallback", ["stop", "hold_last"])
def test_real_cnn_validator_accepts_synthetic_control_history(epoch, fallback):
    args = fixture(epoch, fallback)
    assert validate(args)[0] == epoch
    assert not args[3].state  # validation does not load synthetic Adam moments
    assert args[3].param_groups[0]["lr"] == .01


@pytest.mark.parametrize("field,value", [("lr", .04), ("lr_next", .04), ("control_outcome", "not_due"),
                                         ("epoch", True), ("train_loss", float("nan"))])
def test_history_tampering_rejected(field, value):
    args = fixture()
    args[0]["history"][2][field] = value
    with pytest.raises(ValueError):
        validate(args)


def test_ordinary_validator_does_not_accept_controlled_checkpoint():
    with pytest.raises(ValueError, match="fields or training contract"):
        validate(fixture(), controlled=False)


def test_ordinary_fixed_rate_contract_still_validates_and_rejects_rate_change():
    args = fixture(epoch=2)
    payload = args[0]
    payload.pop("control_snapshot")
    payload.pop("control_decision")
    payload["training_contract"] = "cnn-grid-epoch-v2"
    for row in payload["history"]:
        row.pop("lr_next")
        row.pop("control_outcome")
    assert validate(args, controlled=False)[0] == 2
    payload["history"][1]["lr"] = .02
    with pytest.raises(ValueError, match="epoch history"):
        validate(args, controlled=False)


@pytest.mark.parametrize("fault", ["moment", "adam_setting", "snapshot_rate", "contract", "batch", "gpu"])
def test_control_does_not_relax_existing_guards(fault):
    args = fixture()
    payload, initial, model, optimizer, params = args
    if fault == "moment":
        next(iter(payload["optimizer_state_dict"]["state"].values()))["exp_avg_sq"].fill_(-1)
    elif fault == "adam_setting":
        payload["optimizer_state_dict"]["param_groups"][0]["eps"] = .1
    elif fault == "snapshot_rate":
        payload["optimizer_state_dict"]["param_groups"][0]["lr"] = .03
    elif fault == "contract":
        payload["training_contract"] = "cnn-grid-epoch-v2"
    elif fault == "batch":
        params["checkpoint_interval_batches"] = 1
    else:
        with pytest.raises(ValueError, match="unsupported"):
            _validate_epoch_state(payload, model, optimizer, {}, params, 1, torch.device("cuda"),
                                  control_initial=initial, control_identity=identity())
        return
    with pytest.raises(ValueError):
        validate(args)


def test_missing_history_rejected():
    payload, initial, *_ = fixture()
    payload["history"].pop()
    with pytest.raises(ValueError, match="incomplete"):
        validate_control_history(payload, initial, identity())
