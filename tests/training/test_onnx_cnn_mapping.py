"""Approved CNN weight mapping, CPU construction/export only; no optimizer or fit."""
import copy

import onnx
import pytest
import torch
from onnx import helper

from dsnnml.domain.cnn_architecture import validate_cnn_definition
from dsnnml.domain.cnn_geometry import AXIS_FIELDS
from dsnnml.export.torchscript import torchscript_export
from dsnnml.models.cnn_designed import build_cnn_model
from dsnnml.training.onnx_cnn_mapping import map_cnn_weights
from dsnnml.training.onnx_import import OnnxImportError
from tests.domain.test_cnn_architecture import draft


def target(dimension=2, batch_norm=False):
    raw = draft()
    raw["architecture"].update(spatial_dimension=dimension)
    raw["architecture"]["head"]["dropout"] = 0.
    for block in raw["architecture"]["blocks"]:
        block["batch_norm"] = batch_norm
    return {"component_definition": validate_cnn_definition(raw, require_digest=False),
            "input_variables": ["pressure", "temperature"], "output_variables": ["thrust", "sfc"],
            **{axis: 4 for axis in AXIS_FIELDS[dimension]}}


def export(tmp_path, parameters, *, initialize=None):
    dimension = len([k for k in parameters if k.startswith("grid_")])
    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        network = build_cnn_model(parameters).eval()
        if initialize is not None:
            initialize(network)
        path = tmp_path / "input.onnx"
        torchscript_export(network, torch.zeros(1, 2, *([4] * dimension)), str(path), opset_version=17, dynamo=False,
            do_constant_folding=False, input_names=["grids"], output_names=["predictions"],
            dynamic_axes={"grids": {0: "batch"}, "predictions": {0: "batch"}})
    return network, path.read_bytes()


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("batch_norm", [False, True])
def test_exact_mapping_matches_all_weights_and_does_not_change_rng(tmp_path, dimension, batch_norm):
    parameters = target(dimension, batch_norm)
    before = copy.deepcopy(parameters)
    original, raw = export(tmp_path, parameters)
    rng = torch.get_rng_state().clone()
    report, state = map_cnn_weights(raw, parameters)
    assert torch.equal(rng, torch.get_rng_state()) and parameters == before
    assert report["mapping_status"] == "verified" and not report["training_ready"]
    assert set(state) == set(original.state_dict())
    assert all(torch.equal(value, original.state_dict()[key]) for key, value in state.items())
    second, _ = map_cnn_weights(raw, parameters)
    assert report == second and "initial_equivalence" in report["pending_checks"]


@pytest.fixture
def source(tmp_path):
    parameters = target()
    _, raw = export(tmp_path, parameters)
    proto = onnx.ModelProto()
    proto.ParseFromString(raw)
    return parameters, proto


@pytest.mark.parametrize("fault", ["padding", "stride", "group", "dilation", "transpose_a", "alpha",
    "flatten", "activation", "pool", "weight_shape", "unused", "extra_op", "input_shape", "bias"])
def test_semantic_mismatches_are_not_silently_converted(source, fault):
    parameters, proto = source
    nodes = proto.graph.node
    conv = next(n for n in nodes if n.op_type == "Conv")
    gemm = next(n for n in nodes if n.op_type == "Gemm")
    def attribute(node, name, value):
        kept = [a for a in node.attribute if a.name != name]
        del node.attribute[:]
        node.attribute.extend(kept + [helper.make_attribute(name, value)])
    if fault == "padding":
        attribute(conv, "pads", [0] * 4)
    elif fault == "stride":
        attribute(conv, "strides", [2, 2])
    elif fault == "group":
        attribute(conv, "group", 2)
    elif fault == "dilation":
        attribute(conv, "dilations", [2, 2])
    elif fault == "transpose_a":
        attribute(gemm, "transA", 1)
    elif fault == "alpha":
        attribute(gemm, "alpha", .5)
    elif fault == "flatten":
        attribute(next(n for n in nodes if n.op_type == "Flatten"), "axis", 0)
    elif fault == "activation":
        next(n for n in nodes if n.op_type == "Relu").op_type = "Tanh"
    elif fault == "pool":
        next(n for n in nodes if n.op_type == "GlobalAveragePool").op_type = "GlobalMaxPool"
    elif fault == "weight_shape":
        tensor = next(t for t in proto.graph.initializer if t.name == conv.input[1])
        tensor.dims[0], tensor.dims[1] = tensor.dims[1], tensor.dims[0]
    elif fault == "unused":
        tensor = proto.graph.initializer.add()
        tensor.CopyFrom(proto.graph.initializer[0])
        tensor.name = "unused_weights"
    elif fault == "extra_op":
        output = proto.graph.output[0].name
        nodes.append(helper.make_node("Relu", [output], ["changed-output"]))
        proto.graph.output[0].name = "changed-output"
    elif fault == "input_shape":
        proto.graph.input[0].type.tensor_type.shape.dim[2].dim_value = 5
    elif fault == "bias":
        conv.input.pop()
    with pytest.raises(OnnxImportError):
        map_cnn_weights(proto.SerializeToString(), parameters)


@pytest.mark.parametrize("fault", ["digest", "dropout", "semantics", "training_parameters", "missing_definition"])
def test_target_contract_rejected(source, fault):
    parameters, proto = source
    if fault == "digest":
        parameters["component_definition"]["display_name"] = "changed"
    elif fault == "dropout":
        definition = parameters["component_definition"]
        definition.pop("definition_sha256")
        definition["architecture"]["head"]["dropout"] = .2
        parameters["component_definition"] = validate_cnn_definition(definition, require_digest=False)
    elif fault == "semantics":
        parameters["input_variables"] = ["same", "same"]
    elif fault == "training_parameters":
        parameters["epochs"] = 2
    else:
        parameters.pop("component_definition")
    with pytest.raises(OnnxImportError):
        map_cnn_weights(proto.SerializeToString(), parameters)


def test_explicit_gemm_transpose_mapping_is_exact(source):
    from onnx import numpy_helper

    parameters, proto = source
    _, expected = map_cnn_weights(proto.SerializeToString(), parameters)
    node = next(n for n in proto.graph.node if n.op_type == "Gemm")
    tensor = next(t for t in proto.graph.initializer if t.name == node.input[1])
    tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).T.copy(), tensor.name))
    next(a for a in node.attribute if a.name == "transB").i = 0
    report, actual = map_cnn_weights(proto.SerializeToString(), parameters)
    assert any(b["transform"] == "transpose_2d" for b in report["bindings"])
    assert all(torch.equal(v, actual[k]) for k, v in expected.items())


@pytest.mark.parametrize("fault", ["epsilon", "momentum", "negative_variance"])
def test_batch_norm_policy_and_statistics_cannot_be_guessed(tmp_path, fault):
    parameters = target(batch_norm=True)
    _, raw = export(tmp_path, parameters)
    proto = onnx.ModelProto()
    proto.ParseFromString(raw)
    node = next(n for n in proto.graph.node if n.op_type == "BatchNormalization")
    if fault == "negative_variance":
        # Replace aliases with one dedicated bad variance initializer.
        import numpy as np
        from onnx import numpy_helper

        proto.graph.initializer.append(numpy_helper.from_array(-np.ones(4, dtype=np.float32), "bad_variance"))
        node.input[4] = "bad_variance"
    else:
        next(a for a in node.attribute if a.name == fault).f = .5
    with pytest.raises(OnnxImportError):
        map_cnn_weights(proto.SerializeToString(), parameters)
