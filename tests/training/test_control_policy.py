"""Actual CPU ORT using synthetic fixed weights, not learned policy evidence."""

import hashlib
import json
from dataclasses import asdict, replace

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from dsnnml.training.control_decision import evaluate_control_decision
from dsnnml.training.control_policy import FixedLearningRatePolicy
from tests.training.test_control_checkpoint import identity
from tests.training.test_control_decision import run
from tests.training.test_control_observation import build
from tests.training.test_parameter_control import control


def model():
    graph = helper.make_graph([helper.make_node("Gemm", ["x", "w", "b"], ["y"])], "policy",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 9])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])],
        [numpy_helper.from_array(np.zeros((9, 1), dtype=np.float32), "w"),
         numpy_helper.from_array(np.array([.02], dtype=np.float32), "b")])
    result = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    result.ir_version = 8
    helper.set_model_props(result, {"purpose": "training_controller", "observation_contract": "dsnnml-lr-observation-v1",
        "action_contract": "absolute-lr-v1", "gradient_measurement": "last-training-batch-preclip-l2",
        "policy_id": "fixed-policy", "policy_version": "1",
        "target_component": "CNNFieldEncoder", "target_architecture_sha256": "b" * 64,
        "initial_control_sha256": hashlib.sha256(json.dumps(asdict(control()), sort_keys=True,
            separators=(",", ":"), allow_nan=False).encode("utf-8")).hexdigest()})
    return result


def load(value, **changes):
    raw = value.SerializeToString()
    bound = {**identity(), "policy_sha256": hashlib.sha256(raw).hexdigest()}
    options = {"target_component": "CNNFieldEncoder", "target_architecture_sha256": "b" * 64,
               "initial_control": control()}
    options.update(changes)
    return FixedLearningRatePolicy(raw, bound, **options)


def test_real_ort_and_identity_copy():
    policy = load(model())
    assert policy(build()) == pytest.approx(.02)
    copied = policy.identity
    copied["policy_id"] = "wrong"
    assert policy.identity["policy_id"] == "fixed-policy"
    state, record = evaluate_control_decision(control(), build(), policy, policy.identity, run_status="running")
    assert state.current == pytest.approx(.02) and record["outcome"] == "accepted"
    assert record["identity"] == policy.identity and record["applied"] is False
    with pytest.raises(ValueError, match="identity differs"):
        run(policy)  # helper identity deliberately has an unrelated digest


@pytest.mark.parametrize("fault", ["digest", "purpose", "external", "operator", "shape", "nan"])
def test_invalid_policy_rejected_before_session(fault):
    value = model()
    if fault == "digest":
        with pytest.raises(ValueError, match="bytes differ"):
            FixedLearningRatePolicy(value.SerializeToString(), identity(), target_component="CNNFieldEncoder",
                target_architecture_sha256="b" * 64, initial_control=control())
        return
    if fault == "purpose":
        value.metadata_props[0].value = "business_policy"
    elif fault == "external":
        value.graph.initializer[0].data_location = TensorProto.EXTERNAL
    elif fault == "operator":
        value.graph.node[0].op_type = "Loop"
    elif fault == "shape":
        value.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 10
    else:
        value.graph.initializer[1].CopyFrom(numpy_helper.from_array(np.array([np.nan], dtype=np.float32), "b"))
    with pytest.raises((ValueError, onnx.shape_inference.InferenceError)):
        load(value)


@pytest.mark.parametrize("changes", [
    {"target_component": "LSTMBlackbox"},
    {"target_architecture_sha256": "c" * 64},
    {"initial_control": control(current=.03)},
    {"initial_control": control(maximum=.2)},
    {"initial_control": control(last_epoch=3)},
    {"target_component": " CNNFieldEncoder"},
    {"target_architecture_sha256": "not-a-digest"},
])
def test_scope_mismatch_rejected_before_ort(changes, monkeypatch):
    import onnxruntime

    def unexpected_session(*args, **kwargs):
        pytest.fail("scope mismatch must not create an inference session")
    monkeypatch.setattr(onnxruntime, "InferenceSession", unexpected_session)
    with pytest.raises(ValueError):
        load(model(), **changes)


@pytest.mark.parametrize("changes", [{"maximum": .2}, {"fallback": "hold_last"}, {"current": .03}])
def test_live_configuration_drift_is_not_action_fallback(changes, monkeypatch):
    policy = load(model())
    def unexpected_inference(*args, **kwargs):
        pytest.fail("configuration mismatch must not run inference")
    monkeypatch.setattr(FixedLearningRatePolicy, "__call__", unexpected_inference)
    with pytest.raises(ValueError, match="configuration differs"):
        evaluate_control_decision(replace(control(), **changes), build(), policy, policy.identity,
                                  run_status="running")


def test_valid_progress_may_change_learning_rate():
    policy = load(model())
    state, _ = control().decide(owner="controller", run_status="running", completed_epoch=3, proposed_lr=.02)
    policy.validate_state(state)
