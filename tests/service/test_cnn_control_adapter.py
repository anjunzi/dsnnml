"""Controller wiring without controlled fit; ordinary regression is one epoch."""

import hashlib
import json
from dataclasses import asdict

import numpy as np
import onnx
import pytest
import torch

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_control import CNNControlSession, architecture_sha256
from dsnnml.service.cnn_execution import _parameters, execute_cnn_field
from dsnnml.training.cnn_control_history import validate_control_history
from dsnnml.training.control_policy import FixedLearningRatePolicy
from tests.service.test_cnn_resume import _context, _data, _Interrupt
from tests.training.test_cnn_control_history import fixture
from tests.training.test_control_checkpoint import identity
from tests.training.test_control_policy import load, model
from tests.training.test_parameter_control import control


def session_for(context):
    parameters = _parameters(context)
    initial = control(epochs=parameters["epochs"], warmup=1, interval=1, current=parameters["lr"])
    value = model()
    metadata = {item.key: item.value for item in value.metadata_props}
    digest = architecture_sha256(parameters)
    metadata.update(target_architecture_sha256=digest,
        initial_control_sha256=hashlib.sha256(json.dumps(asdict(initial), sort_keys=True,
            separators=(",", ":")).encode("utf-8")).hexdigest())
    onnx.helper.set_model_props(value, metadata)
    raw = value.SerializeToString()
    bound = {**identity(), "run_id": context.runtime.run_id, "node_id": context.node_id,
             "policy_sha256": hashlib.sha256(raw).hexdigest()}
    policy = FixedLearningRatePolicy(raw, bound, target_component="CNNFieldEncoder",
                                    target_architecture_sha256=digest, initial_control=initial)
    return CNNControlSession(initial, policy, lambda: 30.)


def test_controlled_executor_reaches_safe_point_without_training(tmp_path):
    context = _context(tmp_path / "controlled", _data(tmp_path / "data.npz"))
    session = session_for(context)
    context.cancellation_token = _Interrupt(point="cnn_before_training", occurrence=1)
    with pytest.raises(CancellationRequested):
        execute_cnn_field(context, _controller=session)
    assert session._committer is not None
    assert not session._committer._optimizer.state
    assert not (context.runtime.local_workspace() / "card.json").exists()


@pytest.mark.parametrize("remaining", [0., -1., float("nan"), float("inf"), True])
def test_budget_blocks_warmup_before_any_optimizer_step(tmp_path, monkeypatch, remaining):
    context = _context(tmp_path / "controlled", _data(tmp_path / "data.npz"))
    original = session_for(context)
    session = CNNControlSession(original.initial, original.policy, lambda: remaining)
    def forbidden_step(*args, **kwargs):
        pytest.fail("expired budget must reject before a weight update")
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden_step)
    with pytest.raises(TimeoutError, match="budget"):
        execute_cnn_field(context, _controller=session)
    assert not (context.runtime.local_workspace() / "card.json").exists()


def test_budget_is_read_from_owner_each_time_not_reset():
    values = iter([2., 1., 0.])
    session = CNNControlSession(control(), load(model()), lambda: next(values))
    assert session.check_budget() == 2.
    assert session.check_budget() == 1.
    with pytest.raises(TimeoutError):
        session.check_budget()


def test_default_cnn_one_epoch_still_exports(tmp_path):
    context = _context(tmp_path / "ordinary", _data(tmp_path / "data.npz"),
                       parameters={"epochs": 1, "channels": [2], "batch_size": 9})
    result = execute_cnn_field(context)
    assert result.outputs["summary"]["best_epoch"] == 1


def test_adapter_gradient_decision_and_saved_history_no_training():
    payload, initial, network, optimizer, _ = fixture(epoch=3)
    # Restore hand-made moments, not real training. The epoch's pre-action lr is .01.
    payload["optimizer_state_dict"]["param_groups"][0]["lr"] = .01
    optimizer.load_state_dict(payload["optimizer_state_dict"])
    policy = load(model())
    adapter = CNNControlSession(initial, policy, lambda: 30.)
    adapter.attach(optimizer, None)
    for parameter in network.parameters():
        parameter.grad = torch.ones_like(parameter)
    before = [p.grad.clone() for p in network.parameters()]
    adapter.capture_gradient(network)
    assert adapter._gradient == pytest.approx(2 ** .5)
    payload["history"][-1].update(lr_next=.01, control_outcome="not_due")
    saved = []
    adapter.save_progress(payload, saved.append, payload["history"], new_epoch=True)
    state = validate_control_history(saved[0], initial, policy.identity)
    assert state.current == pytest.approx(.02)
    assert payload["history"][-1]["lr_next"] == state.current
    assert optimizer.param_groups[0]["lr"] == state.current
    assert all(torch.equal(p.grad, expected) for p, expected in zip(network.parameters(), before))
    with pytest.raises(ValueError, match="single-use"):
        adapter.attach(optimizer, None)


@pytest.mark.parametrize("fault", ["missing", "nonfinite"])
def test_bad_gradient_rejected(fault):
    adapter = CNNControlSession(control(), load(model()), lambda: 30.)
    network = torch.nn.Linear(1, 1)
    if fault == "nonfinite":
        for parameter in network.parameters():
            parameter.grad = torch.full_like(parameter, float("nan"))
    with pytest.raises(ValueError, match="gradient"):
        adapter.capture_gradient(network)


def test_other_recipe_and_cross_run_rejected_before_training(tmp_path):
    context = _context(tmp_path / "controlled", _data(tmp_path / "data.npz"))
    session = session_for(context)
    parameters = _parameters(context)
    with pytest.raises(ValueError, match="target differs"):
        session.validate_context(context, {**parameters, "channels": [2]})
    context.runtime.metadata["resume_source_run_id"] = "another-run"
    with pytest.raises(ValueError, match="same-run"):
        session.validate_context(context, parameters)


@pytest.mark.parametrize("failure", ["stop", "budget", "save"])
def test_control_exit_never_silently_continues(failure):
    payload, initial, network, optimizer, _ = fixture(epoch=3)
    value = model()
    if failure == "stop":
        value.graph.initializer[1].CopyFrom(onnx.numpy_helper.from_array(np.array([.2], dtype=np.float32), "b"))
    adapter = CNNControlSession(initial, load(value), lambda: 0. if failure == "budget" else 30.)
    adapter.attach(optimizer, None)
    for parameter in network.parameters():
        parameter.grad = torch.ones_like(parameter)
    adapter.capture_gradient(network)
    payload["history"][-1].update(lr_next=.01, control_outcome="not_due")
    saved = []
    def save(candidate):
        if failure == "save":
            raise OSError("uncertain checkpoint save")
        saved.append(candidate)
    expected = {"stop": RuntimeError, "budget": TimeoutError, "save": OSError}[failure]
    with pytest.raises(expected):
        adapter.save_progress(payload, save, payload["history"], new_epoch=True)
    assert optimizer.param_groups[0]["lr"] == .01
    if failure == "stop":
        assert saved[0]["history"][-1]["control_outcome"] == "stop"
        assert payload["history"][-1]["control_outcome"] == "stop"
    else:
        assert saved == [] and payload["history"][-1]["control_outcome"] == "not_due"
    if failure == "save":
        with pytest.raises(RuntimeError, match="fenced"):
            _ = adapter._committer.state
