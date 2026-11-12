"""Real checkpoint/re-entry with synthetic CNN states; NO training is performed."""

import hashlib
import json
import math
from copy import deepcopy

import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.models.cnn_designed import build_cnn_model
from dsnnml.service.cnn_execution import _parameters, _training_fingerprint, execute_cnn_field
from dsnnml.training.cnn_data import open_cnn_dataset
from dsnnml.training.control_checkpoint import encode_control_checkpoint
from tests.service.test_cnn_control_adapter import session_for
from tests.service.test_cnn_resume import _context, _data, _Interrupt, _store


def prepared(tmp_path, fault):
    path = _data(tmp_path / "data.npz")
    context = _context(tmp_path / "controlled", path)
    controller = session_for(context)
    parameters = _parameters(context)
    network = build_cnn_model(parameters)
    optimizer = torch.optim.Adam(network.parameters(), lr=parameters["lr"])
    with open_cnn_dataset(path, parameters, workspace=context.runtime.local_workspace()) as data:
        normalization = dict(zip(("input_mean", "input_scale", "output_mean", "output_scale"),
                                 (torch.from_numpy(v) for v in data.training_statistics())))
        steps = 2 * math.ceil(len(data.train_grids) / parameters["batch_size"])
    weights = deepcopy(network.state_dict())
    for name, tensor in weights.items():
        if name.endswith("num_batches_tracked"):
            tensor.fill_(steps)  # synthetic counter, never real batch updates
    adam = deepcopy(optimizer.state_dict())
    adam["param_groups"][0]["lr"] = .02
    for key, parameter in zip(adam["param_groups"][0]["params"], network.parameters()):
        adam["state"][key] = dict(step=torch.tensor(float(steps)), exp_avg=torch.zeros_like(parameter),
                                  exp_avg_sq=torch.zeros_like(parameter))
    state, _ = controller.initial.decide(owner="controller", run_status="running", completed_epoch=2, proposed_lr=.02)
    sha = hashlib.sha256(path.read_bytes()).hexdigest()
    fingerprint = hashlib.sha256(json.dumps({"training": _training_fingerprint(context, parameters, sha),
        "control": controller.fingerprint}, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    history = [dict(epoch=1, train_loss=2., val_loss=2., lr=parameters["lr"], lr_next=parameters["lr"],
                    control_outcome="not_due"),
               dict(epoch=2, train_loss=1., val_loss=1., lr=parameters["lr"], lr_next=.02, control_outcome="accepted")]
    payload = dict(total_epochs=3, training_contract="cnn-controlled-epoch-v1", training_fingerprint=fingerprint,
        dataset_sha256=sha, training_device_type="cpu", training_device_index=None, parameters=parameters,
        model_state_dict=weights, best_state_dict=deepcopy(weights), optimizer_state_dict=adam,
        best_epoch=2, best_val_loss=1., history=history, torch_rng_state=torch.get_rng_state(),
        data_loader_generator_state=torch.Generator().manual_seed(parameters["seed"]).get_state(), cuda_rng_state=None,
        control_snapshot=encode_control_checkpoint(state, controller.initial, controller.identity,
                                                  completed_epoch=2).decode("utf-8"),
        control_decision=None, **normalization)
    if fault == "optimizer":
        adam["param_groups"][0]["lr"] = parameters["lr"]
    elif fault == "history":
        history[-1]["lr_next"] = .03
    elif fault == "fingerprint":
        payload["training_fingerprint"] = "0" * 64
    store = _store(context)
    store.save(payload, completed_epoch=2)
    return context, controller, store, steps


@pytest.mark.parametrize("fault", [None, "optimizer", "history", "fingerprint", "controller_missing"])
def test_real_reopen_restores_or_rejects_before_training(tmp_path, monkeypatch, fault):
    context, controller, store, steps = prepared(tmp_path, fault)
    before = store.manifest_path.read_bytes()
    context.cancellation_token = _Interrupt(point="cnn_before_training", occurrence=1)
    def forbidden_step(*args, **kwargs):
        pytest.fail("synthetic recovery test must never train")
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden_step)
    if fault is None:
        with pytest.raises(CancellationRequested):
            execute_cnn_field(context, _controller=controller)
        assert controller._committer.state.current == .02
        assert controller._committer.state.last_epoch == 2
        restored = controller._committer._optimizer
        assert restored.param_groups[0]["lr"] == .02
        assert all(item["step"].item() == steps for item in restored.state.values())
    else:
        with pytest.raises(ValueError):
            execute_cnn_field(context, _controller=None if fault == "controller_missing" else controller)
        assert controller._committer is None
    assert store.manifest_path.read_bytes() == before
    assert not (context.runtime.local_workspace() / "card.json").exists()
