"""Structural import checks only: synthetic protobufs, no execution or training."""
import hashlib

import onnx
import pytest
from onnx import TensorProto, helper

from dsnnml.export.torchscript import torchscript_export
from dsnnml.training.onnx_import import OnnxImportError, inspect_model_bytes, read_model_bytes


def model():
    graph = helper.make_graph([helper.make_node("MatMul", ["x", "w"], ["y"])], "linear",
        [helper.make_tensor_value_info("x", TensorProto.FLOAT, ["batch", 2])],
        [helper.make_tensor_value_info("y", TensorProto.FLOAT, ["batch", 1])],
        [helper.make_tensor("w", TensorProto.FLOAT, [2, 1], [.25, .5])])
    return helper.make_model(graph, opset_imports=[helper.make_opsetid("", 17)], ir_version=8)


def test_inspection_is_identity_bound_and_never_grants_training(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("inspection must not load external files or infer/execute shapes")
    monkeypatch.setattr(onnx, "load", forbidden)
    monkeypatch.setattr(onnx.shape_inference, "infer_shapes", forbidden)
    raw = model().SerializeToString()
    result = inspect_model_bytes(raw)
    assert result["structural_status"] == "verified" and result["training_ready"] is False
    assert result["source_sha256"] == hashlib.sha256(raw).hexdigest()
    assert result["operators"] == {"MatMul": 1}
    assert result["tensors"][0]["shape"] == [2, 1]
    assert "initial_equivalence" in result["pending_checks"]
    assert inspect_model_bytes(raw) == result


@pytest.mark.parametrize("fault,code", [
    ("external", "ONNX_EXTERNAL_DATA_FORBIDDEN"), ("external_constant", "ONNX_EXTERNAL_DATA_FORBIDDEN"),
    ("sparse", "ONNX_GRAPH_UNSUPPORTED"), ("training", "ONNX_EXECUTION_CONTENT_FORBIDDEN"),
    ("function", "ONNX_EXECUTION_CONTENT_FORBIDDEN"), ("custom_domain", "ONNX_OPERATOR_UNSUPPORTED"),
    ("control_flow", "ONNX_OPERATOR_UNSUPPORTED"), ("nested", "ONNX_ATTRIBUTE_UNSUPPORTED"),
    ("hidden_graph", "ONNX_ATTRIBUTE_UNSUPPORTED"), ("opset", "ONNX_OPSET_UNSUPPORTED"),
    ("second_opset", "ONNX_OPSET_UNSUPPORTED"), ("ir", "ONNX_VERSION_UNSUPPORTED"),
    ("nan", "ONNX_NONFINITE"), ("infinite_attr", "ONNX_NONFINITE"),
    ("rank", "ONNX_TENSOR_LIMIT"), ("giant_shape", "ONNX_TENSOR_LIMIT"),
    ("zero_shape", "ONNX_TENSOR_LIMIT"), ("dtype", "ONNX_TENSOR_UNSUPPORTED"),
    ("segment", "ONNX_TENSOR_UNSUPPORTED"), ("count", "ONNX_TENSOR_DATA_INVALID"),
    ("mixed_storage", "ONNX_TENSOR_DATA_INVALID"), ("raw_size", "ONNX_TENSOR_DATA_INVALID"),
    ("dynamic_feature", "ONNX_INTERFACE_UNSUPPORTED"), ("unknown_dimension", "ONNX_INTERFACE_UNSUPPORTED"),
    ("string_input", "ONNX_INTERFACE_UNSUPPORTED"), ("initializer_input", "ONNX_GRAPH_INVALID"),
    ("duplicate_weight", "ONNX_GRAPH_INVALID"), ("undefined", "ONNX_GRAPH_INVALID"),
    ("redefine", "ONNX_GRAPH_INVALID"), ("missing_output", "ONNX_GRAPH_INVALID"),
    ("name", "ONNX_NAME_INVALID"), ("repeated_attribute", "ONNX_ATTRIBUTE_INVALID"),
])
def test_rejects_unapproved_or_malformed_content(fault, code):
    value = model()
    graph, tensor, node = value.graph, value.graph.initializer[0], value.graph.node[0]
    if fault in {"external", "external_constant"}:
        tensor.data_location = TensorProto.EXTERNAL
        entry = tensor.external_data.add()
        entry.key, entry.value = "location", "../../private.bin"
        if fault == "external_constant":
            constant = helper.make_node("Constant", [], ["other"], value=tensor)
            graph.node.insert(0, constant)
            del graph.initializer[:]
    elif fault == "sparse":
        graph.sparse_initializer.add()
    elif fault == "training":
        value.training_info.add()
    elif fault == "function":
        value.functions.add()
    elif fault == "custom_domain":
        node.domain = "custom"
    elif fault == "control_flow":
        node.op_type = "If"
    elif fault in {"nested", "hidden_graph"}:
        attribute = node.attribute.add()
        attribute.name = "body"
        attribute.type = onnx.AttributeProto.GRAPH if fault == "nested" else onnx.AttributeProto.INT
        attribute.g.CopyFrom(model().graph)
    elif fault == "opset":
        value.opset_import[0].version = 99
    elif fault == "second_opset":
        value.opset_import.add().CopyFrom(value.opset_import[0])
    elif fault == "ir":
        value.ir_version = 99
    elif fault == "nan":
        tensor.float_data[0] = float("nan")
    elif fault == "infinite_attr":
        node.attribute.append(helper.make_attribute("alpha", float("inf")))
    elif fault == "rank":
        tensor.dims.extend([1] * 8)
    elif fault == "giant_shape":
        tensor.dims[0] = 2**60
    elif fault == "zero_shape":
        tensor.dims[0] = 0
    elif fault == "dtype":
        tensor.data_type = TensorProto.DOUBLE
    elif fault == "segment":
        tensor.segment.begin = 0
    elif fault == "count":
        tensor.float_data.pop()
    elif fault in {"mixed_storage", "raw_size"}:
        tensor.raw_data = b"bad"
        if fault == "raw_size":
            del tensor.float_data[:]
    elif fault == "dynamic_feature":
        graph.input[0].type.tensor_type.shape.dim[1].dim_param = "features"
    elif fault == "unknown_dimension":
        graph.input[0].type.tensor_type.shape.dim[1].Clear()
    elif fault == "string_input":
        graph.input[0].type.tensor_type.elem_type = TensorProto.STRING
    elif fault == "initializer_input":
        graph.input[0].name = "w"
    elif fault == "duplicate_weight":
        graph.initializer.add().CopyFrom(tensor)
    elif fault == "undefined":
        node.input[0] = "later"
    elif fault == "redefine":
        node.output[0] = "x"
    elif fault == "missing_output":
        graph.output[0].name = "missing"
    elif fault == "name":
        tensor.name = "bad\nname"
    elif fault == "repeated_attribute":
        node.attribute.extend([helper.make_attribute("alpha", 1.), helper.make_attribute("alpha", 2.)])
    with pytest.raises(OnnxImportError) as error:
        inspect_model_bytes(value.SerializeToString())
    assert error.value.code == code


def test_bounds_and_unknown_fields_precede_standard_checker(monkeypatch):
    from dsnnml.training import onnx_import

    raw = model().SerializeToString()
    with pytest.raises(OnnxImportError, match="未知字段"):
        inspect_model_bytes(raw + b"\x80\x7d\x01")
    monkeypatch.setattr(onnx_import, "MAX_MODEL_BYTES", len(raw) - 1)
    with pytest.raises(OnnxImportError) as error:
        inspect_model_bytes(raw)
    assert error.value.code == "ONNX_BYTE_LIMIT"


def test_materialized_source_read_is_bounded_and_unchanged(tmp_path):
    path = tmp_path / "model.onnx"
    raw = model().SerializeToString()
    path.write_bytes(raw)
    assert read_model_bytes(path) == raw
    assert path.read_bytes() == raw
    path.write_bytes(b"")
    with pytest.raises(OnnxImportError) as error:
        read_model_bytes(path)
    assert error.value.code == "ONNX_BYTE_LIMIT"


def test_invalid_protobuf_and_invalid_standard_operator_schema():
    with pytest.raises(OnnxImportError) as error:
        inspect_model_bytes(b"not protobuf")
    assert error.value.code == "ONNX_PARSE_INVALID"
    value = model()
    value.graph.node[0].attribute.append(helper.make_attribute("unsupported_attribute", 3))
    with pytest.raises(OnnxImportError) as error:
        inspect_model_bytes(value.SerializeToString())
    assert error.value.code == "ONNX_GRAPH_INVALID"


def test_existing_cnn_export_is_inspectable_without_training(tmp_path):
    import torch

    from dsnnml.models.cnn_field import CNNFieldConfig, CNNFieldEncoder

    path = tmp_path / "untrained-cnn.onnx"
    with torch.random.fork_rng(devices=[]):
        network = CNNFieldEncoder(CNNFieldConfig(in_channels=2, channels=[4], n_outputs=2)).eval()
        torchscript_export(network, torch.zeros(1, 2, 4, 5), str(path), opset_version=17,
            input_names=["grids"], output_names=["predictions"],
            dynamic_axes={"grids": {0: "batch"}, "predictions": {0: "batch"}})
    result = inspect_model_bytes(read_model_bytes(path))
    assert result["operators"]["Conv"] == 1
    assert result["inputs"][0]["shape"] == ["batch", 2, 4, 5]
    assert result["training_ready"] is False
