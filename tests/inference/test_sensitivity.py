import json

import numpy as np
import onnx
import pytest
from onnx import TensorProto, helper, numpy_helper

from dsnnml.inference import InferenceEngine
from dsnnml.inference.sensitivity import analyze_registered_model


@pytest.fixture
def registered(tmp_path):
    graph = helper.make_graph([helper.make_node("MatMul", ["x", "w"], ["y"])], "linear",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, [1, 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, [1, 1])],
        [numpy_helper.from_array(np.array([[3.], [1.]], dtype=np.float32), "w")])
    model = helper.make_model(graph, opset_imports=[helper.make_opsetid("", 13)])
    model.ir_version = 7
    path = tmp_path / "linear.onnx"
    onnx.save(model, path)
    engine = InferenceEngine()
    info = engine.register_model("linear", str(path))
    return engine, info


def options():
    return dict(output_index=0, input_units=["1", "1"], output_name="响应", output_unit="1")


def request():
    return dict(method="morris", bounds=[[0, 1], [0, 1]], input_names=["a", "b"], sample_count=4)


def test_real_onnx_scalar_report(registered):
    engine, info = registered
    result = analyze_registered_model(engine, info.model_id, info.model_sha256, request(), **options())
    assert result["metrics"]["mu_star"] == pytest.approx([3, 1], abs=1e-5)
    assert result["evaluated_rows"] == 12
    assert result["model"]["model_sha256"] == info.model_sha256
    assert result["output_selection"]["name"] == "响应"
    json.dumps(result, allow_nan=False)


@pytest.mark.parametrize("change", [{"output_index": True}, {"output_index": 1},
    {"input_units": []}, {"output_unit": ""}, {"timeout_seconds": 0}])
def test_invalid_selection_never_predicts(registered, monkeypatch, change):
    engine, info = registered
    monkeypatch.setattr(engine, "predict", lambda *a: pytest.fail("invalid selection ran inference"))
    with pytest.raises(ValueError):
        analyze_registered_model(engine, info.model_id, info.model_sha256, request(), **dict(options(), **change))


def test_identity_and_float32_bounds_rejected(registered, monkeypatch):
    engine, info = registered
    monkeypatch.setattr(engine, "predict", lambda *a: pytest.fail("invalid identity ran inference"))
    with pytest.raises(ValueError, match="identity"):
        analyze_registered_model(engine, info.model_id, "0" * 64, request(), **options())
    value = dict(request(), bounds=[[1e40, 2e40], [0, 1]])
    with pytest.raises(ValueError, match="float32"):
        analyze_registered_model(engine, info.model_id, info.model_sha256, value, **options())


def test_cancellation_before_native_inference(registered, monkeypatch):
    engine, info = registered
    monkeypatch.setattr(engine, "predict", lambda *a: pytest.fail("cancel ignored"))
    def cancel():
        raise RuntimeError("cancelled")
    with pytest.raises(RuntimeError, match="cancelled"):
        analyze_registered_model(engine, info.model_id, info.model_sha256, request(),
                                 check_cancelled=cancel, **options())
