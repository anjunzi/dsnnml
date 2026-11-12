"""Pure planning only: no training, policy loading, Run creation or file IO."""

import hashlib
import json
from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict
from types import SimpleNamespace

import pytest

from dsnnml.service.cnn_control_plan import (
    ControlPlanError,
    architecture_sha256,
    plan_cnn_control,
    validate_control_scope,
)
from dsnnml.service.cnn_execution import _parameters
from dsnnml.training.parameter_control import LearningRateControl


def fixture():
    context = SimpleNamespace(component="CNNFieldEncoder", parameters={
        "input_variables": [" x "], "output_variables": ["y"], "grid_height": 3, "grid_width": 4,
        "epochs": 3,
    }, runtime=SimpleNamespace(device="cpu", metadata={}))
    config = dict(warmup=1, interval=1, minimum=0.0001, maximum=0.1)
    initial = LearningRateControl(epochs=3, current=0.001, **config)
    digest = hashlib.sha256(json.dumps(asdict(initial), sort_keys=True,
                                      separators=(",", ":"), allow_nan=False).encode()).hexdigest()
    ref = dict(policy_id="policy", policy_version="1", policy_sha256="a" * 64,
               target_component="CNNFieldEncoder", architecture_sha256=architecture_sha256(_parameters(context)),
               initial_sha256=digest, qualification_version="1")
    return context, config, ref


def test_plan_is_immutable_normalized_and_not_training_permission(monkeypatch):
    from dsnnml.training.control_policy import FixedLearningRatePolicy

    def forbidden(*args, **kwargs):
        pytest.fail("planner must not load or execute a policy")
    monkeypatch.setattr(FixedLearningRatePolicy, "__init__", forbidden)
    context, config, ref = fixture()
    before = deepcopy(context.parameters)
    plan = plan_cnn_control(context, config, ref, budget_id="budget")
    assert context.parameters == before
    assert json.loads(plan.canonical_json)["parameters"]["input_variables"] == ["x"]
    assert plan.training_ready is False
    assert len(plan.pending_gates) == 4
    assert plan.sha256 == hashlib.sha256(plan.canonical_json.encode()).hexdigest()
    context.parameters["input_variables"][0] = "changed"
    ref["policy_id"] = "changed"
    config["warmup"] = 20
    assert "changed" not in plan.canonical_json
    with pytest.raises(FrozenInstanceError):
        plan.sha256 = "changed"
    with pytest.raises(FrozenInstanceError):
        plan.training_ready = True


@pytest.mark.parametrize("key,value,code", [
    ("warmup", True, "invalid_control_values"), ("interval", 1.0, "invalid_control_values"),
    ("minimum", float("nan"), "invalid_control_values"), ("maximum", float("inf"), "invalid_control_values"),
    ("maximum", 10**1000, "invalid_control_values"), ("fallback", "clip", "invalid_control_values"),
    ("current", .01, "invalid_control_fields"), ("epochs", 10, "invalid_control_fields"),
    ("last_epoch", 2, "invalid_control_fields"), ("qualified", True, "invalid_control_fields"),
])
def test_control_rejection_codes(key, value, code):
    context, config, ref = fixture()
    config[key] = value
    with pytest.raises(ControlPlanError) as caught:
        plan_cnn_control(context, config, ref, budget_id="budget")
    assert caught.value.code == code


@pytest.mark.parametrize("key,value,code", [
    ("qualified", True, "invalid_policy_fields"), ("path", "policy.onnx", "invalid_policy_fields"),
    ("policy_sha256", "A" * 64, "invalid_policy_identity"),
    ("policy_version", 1, "invalid_policy_identity"),
    ("qualification_version", "", "invalid_policy_identity"),
    ("target_component", "LSTMBlackbox", "policy_target_mismatch"),
    ("initial_sha256", "b" * 64, "policy_target_mismatch"),
    ("architecture_sha256", "b" * 64, "policy_target_mismatch"),
])
def test_reference_is_closed_and_bound(key, value, code):
    context, config, ref = fixture()
    ref[key] = value
    with pytest.raises(ControlPlanError) as caught:
        plan_cnn_control(context, config, ref, budget_id="budget")
    assert caught.value.code == code


@pytest.mark.parametrize("metadata", [
    {"execution_shape": "cnn_temporal_v1"}, {"resume_source_run_id": "parent"},
    {"onnx_initialization_order": None},
])
def test_shared_scope_rejects_unsupported_execution(metadata):
    context, config, ref = fixture()
    context.runtime.metadata = metadata
    with pytest.raises(ControlPlanError, match="unsupported_control_scope"):
        plan_cnn_control(context, config, ref, budget_id="budget")


@pytest.mark.parametrize("budget", [None, True, "", " b", "b" * 129])
def test_budget_identity_only_not_reservation(budget):
    context, config, ref = fixture()
    with pytest.raises(ControlPlanError, match="invalid_budget_identity"):
        plan_cnn_control(context, config, ref, budget_id=budget)


def test_plan_hash_binds_budget_and_full_training_recipe():
    context, config, ref = fixture()
    first = plan_cnn_control(context, config, ref, budget_id="one")
    assert first == plan_cnn_control(context, dict(reversed(list(config.items()))), ref, budget_id="one")
    assert first.sha256 != plan_cnn_control(context, config, ref, budget_id="two").sha256
    context.parameters["batch_size"] = 3
    assert first.sha256 != plan_cnn_control(context, config, ref, budget_id="one").sha256


def test_shared_scope_preserves_hpo_and_incremental_exclusions():
    context, config, _ = fixture()
    initial = LearningRateControl(epochs=3, current=.001, **config)
    for key in ("hpo", "incremental", "checkpoint_interval_batches"):
        params = _parameters(context)
        params[key] = 1
        with pytest.raises(ControlPlanError, match="unsupported_control_scope"):
            validate_control_scope(context, params, initial)


def test_architecture_hash_preserves_previous_contract():
    context, _, _ = fixture()
    parameters = _parameters(context)
    expected = {key: parameters[key] for key in (
        "channels", "kernel_size", "input_variables", "output_variables", "grid_height", "grid_width")}
    assert architecture_sha256(parameters) == hashlib.sha256(json.dumps(
        expected, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()).hexdigest()


@pytest.mark.parametrize("fault", ["gpu", "component", "runtime", "batch_checkpoint"])
def test_scope_rejects_other_execution_modes(fault):
    context, config, ref = fixture()
    if fault == "gpu":
        context.runtime.device = "cuda"
    elif fault == "component":
        context.component = "LSTMBlackbox"
    elif fault == "runtime":
        context.runtime = None
    else:
        context.parameters["checkpoint_interval_batches"] = 1
    with pytest.raises(ControlPlanError, match="unsupported_control_scope"):
        plan_cnn_control(context, config, ref, budget_id="budget")


@pytest.mark.parametrize("key,value", [("kernel_size", 2), ("grid_height", True), ("unknown", 1)])
def test_real_cnn_resolver_rejects_invalid_recipe(key, value):
    context, config, ref = fixture()
    context.parameters[key] = value
    with pytest.raises(ControlPlanError, match="invalid_cnn_parameters"):
        plan_cnn_control(context, config, ref, budget_id="budget")
