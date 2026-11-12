"""EWC internal state round trips and fail-closed contracts, no training."""

import copy

import pytest
import torch
from torch import nn

from dsnnml.training.online import EWC
from dsnnml.training.resume_checkpoint import RunCheckpointStore


def make():
    model = nn.Linear(1, 1, bias=False)
    model.weight.data.fill_(1)
    ewc = EWC(model, 2.)
    ewc.consolidate([(torch.tensor([[2.]]), torch.zeros(1, 1))],
                    lambda m, x, y: (m(x) - y).square().mean())
    model.weight.data.add_(.5)
    return model, ewc


def test_round_trip_through_existing_checkpoint_store(tmp_path):
    model, source = make()
    store = RunCheckpointStore(tmp_path, component="CNN", node_id="cnn",
                               execution_fingerprint="a" * 64)
    store.save({"model": model.state_dict(), "ewc": source.state_dict()}, completed_epoch=0)
    payload, status = store.load(tmp_path)
    assert status == "restored"
    restored_model = nn.Linear(1, 1, bias=False)
    restored_model.load_state_dict(payload["model"])
    target = EWC(restored_model, 2.)
    target.load_state_dict(payload["ewc"])
    assert target.state.batches_seen == 1
    assert target.penalty().item() == source.penalty().item() == 16
    assert torch.autograd.grad(target.penalty(), restored_model.weight)[0].item() == 64
    assert restored_model.weight.item() == 1.5  # load EWC must not load anchor into model


def test_payload_and_loaded_state_are_independent_copies():
    model, source = make()
    payload = source.state_dict()
    target = EWC(model, 2.)
    target.load_state_dict(payload)
    payload["anchor"]["weight"].fill_(10)
    payload["fisher"]["weight"].zero_()
    assert target.penalty().item() == source.penalty().item() == 16


@pytest.mark.parametrize("bad", ["version", "extra", "missing", "strength", "bool_strength",
                                "count", "bool_count", "zero_count", "names", "shape", "dtype",
                                "nan", "negative", "requires_grad", "nontensor"])
def test_bad_payload_is_atomic(bad):
    _, ewc = make()
    old = ewc.state
    payload = copy.deepcopy(ewc.state_dict())
    if bad == "version":
        payload["contract_id"] = "other"
    elif bad == "extra":
        payload["extra"] = 1
    elif bad == "missing":
        del payload["fisher"]
    elif bad == "strength":
        payload["lambda_ewc"] = 3.
    elif bad == "bool_strength":
        payload["lambda_ewc"] = True
    elif bad in ("count", "bool_count", "zero_count"):
        payload["batches_seen"] = {"count": -1, "bool_count": True, "zero_count": 0}[bad]
    elif bad == "names":
        payload["anchor"]["extra"] = torch.zeros(1)
    elif bad == "shape":
        payload["anchor"]["weight"] = torch.zeros(1)
    elif bad == "dtype":
        payload["anchor"]["weight"] = payload["anchor"]["weight"].double()
    elif bad == "nan":
        payload["anchor"]["weight"].fill_(float("nan"))
    elif bad == "negative":
        payload["fisher"]["weight"].fill_(-1)
    elif bad == "requires_grad":
        payload["anchor"]["weight"].requires_grad_(True)
    else:
        payload["anchor"]["weight"] = [[1.]]
    with pytest.raises(ValueError):
        ewc.load_state_dict(payload)
    assert ewc.state is old
    assert ewc.penalty().item() == 16


@pytest.mark.parametrize("change", ["freeze", "add", "reshape", "precision", "nan", "overflow"])
def test_model_changes_are_not_silently_ignored(change):
    model, ewc = make()
    if change == "freeze":
        model.requires_grad_(False)
    elif change == "add":
        model.register_parameter("new", nn.Parameter(torch.ones(1)))
    elif change == "reshape":
        model.weight = nn.Parameter(torch.ones(1, 2))
    elif change == "precision":
        model.double()
    elif change == "nan":
        model.weight.data.fill_(float("nan"))
    else:
        model.weight.data.fill_(1e30)
    with pytest.raises(ValueError):
        ewc.penalty()


def test_empty_state_and_parameterless_model():
    ewc = EWC(nn.Identity())
    payload = ewc.state_dict()
    ewc.load_state_dict(payload)
    assert ewc.penalty().item() == 0
    assert payload["batches_seen"] == 0
