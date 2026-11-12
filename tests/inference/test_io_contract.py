"""Vector/step contracts and atomic recurrent feedback; no training."""

from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper

from dsnnml.inference import EngineError, InferenceEngine


def recurrent(path, *, missing=False):
    names = ["c_0_new", "y", "h_0_new"]
    if missing:
        names.remove("h_0_new")
    def tensor(name):
        return helper.make_tensor_value_info(name, TensorProto.FLOAT, [1, 1])
    graph = helper.make_graph([
        helper.make_node("Add", ["x", "h_0"], ["y"]),
        helper.make_node("Add", ["h_0", "one"], ["h_0_new"]),
        helper.make_node("Add", ["c_0", "two"], ["c_0_new"]),
    ], "reordered", [tensor(name) for name in ["x", "h_0", "c_0"]],
        [tensor(name) for name in names], [
            helper.make_tensor("one", TensorProto.FLOAT, [1], [1]),
            helper.make_tensor("two", TensorProto.FLOAT, [1], [2]),
        ])
    value = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    value.ir_version = 8
    onnx.save(value, str(path))
    return str(path)


def test_named_outputs_and_atomic_feedback(tmp_path):
    engine = InferenceEngine()
    engine.register_model("v1", recurrent(tmp_path / "step.onnx"))
    info = engine.create_session("v1")
    np.testing.assert_array_equal(engine.step(info.session_id, [0])[0], [0])
    session = engine._sessions[info.session_id]
    np.testing.assert_array_equal(session.states["h_0"], [[1]])
    np.testing.assert_array_equal(session.states["c_0"], [[2]])
    original = engine._models["v1"]["session"]

    def corrupt(names, feeds):
        outputs = original.run(names, feeds)
        outputs[-1][:] = np.nan
        return outputs

    engine._models["v1"]["session"] = SimpleNamespace(run=corrupt)
    with pytest.raises(EngineError, match="输出"):
        engine.step(info.session_id, [0])
    assert engine.session_stats(info.session_id)["count"] == 1
    np.testing.assert_array_equal(session.states["h_0"], [[1]])
    np.testing.assert_array_equal(session.states["c_0"], [[2]])
    engine._models["v1"]["session"] = original
    np.testing.assert_array_equal(engine.step(info.session_id, [0])[0], [1])


def test_incomplete_real_state_outputs_are_not_registered(tmp_path):
    engine = InferenceEngine()
    with pytest.raises(EngineError, match="_new"):
        engine.register_model("bad", recurrent(tmp_path / "bad.onnx", missing=True))
    assert engine.list_models() == []


@pytest.mark.parametrize("bad", [[np.nan], [np.inf], [[1], [2]], [[[1]]], [], 1])
def test_bad_input_keeps_state_and_statistics(bad, tmp_path):
    engine = InferenceEngine()
    engine.register_model("v1", recurrent(tmp_path / "step.onnx"))
    session = engine.create_session("v1")
    with pytest.raises(EngineError):
        engine.step(session.session_id, bad)
    assert engine.session_stats(session.session_id)["count"] == 0
    np.testing.assert_array_equal(engine.step(session.session_id, [0])[0], [0])


@pytest.mark.parametrize("case", ["dtype", "rank", "zero", "symbol_feature", "state_shape", "extra"])
def test_invalid_signature(case):
    def item(name, shape):
        return SimpleNamespace(name=name, shape=shape, type="tensor(float)")
    inputs = [item("x", [1, 1]), item("h_0", [1, 2])]
    outputs = [item("y", [1, 1]), item("h_0_new", [1, 2])]
    if case == "dtype":
        inputs[0].type = "tensor(double)"
    elif case == "rank":
        inputs[0].shape = [1, 1, 1]
    elif case == "zero":
        inputs[0].shape = [1, 0]
    elif case == "symbol_feature":
        inputs[0].shape = [1, "feature"]
    elif case == "state_shape":
        outputs[1].shape = [1, 3]
    else:
        outputs.append(item("extra", [1, 1]))
    with pytest.raises(EngineError):
        InferenceEngine()._contract(inputs, outputs, "bad")


def test_corrupt_onnx_is_engine_error(tmp_path):
    path = tmp_path / "bad.onnx"
    path.write_bytes(b"not onnx")
    engine = InferenceEngine()
    with pytest.raises(EngineError, match="加载"):
        engine.register_model("bad", str(path))
    assert engine.list_models() == []
