"""Explicit flat channel-first source contract, never implicit graph conversion."""
import math
from pathlib import Path

import numpy as np
import onnx
import pytest
import torch
from onnx import helper, numpy_helper

from dsnnml.domain.cnn_geometry import AXIS_FIELDS
from dsnnml.export.torchscript import torchscript_export
from dsnnml.training.onnx_cnn_equivalence import verify_initial_equivalence
from dsnnml.training.onnx_cnn_mapping import map_cnn_weights
from dsnnml.training.onnx_import import OnnxImportError
from tests.training.test_onnx_cnn_normalization import normalized_source


def flattened_source(tmp_path, dimension=2, batch_norm=False, spatial_shape=None):
    parameters, source, _ = normalized_source(tmp_path, dimension, batch_norm)
    spatial_shape = spatial_shape or [4] * dimension
    parameters.update(dict(zip(AXIS_FIELDS[dimension], spatial_shape)))

    class FlatSource(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.source = source

        def forward(self, values):
            return self.source(values.reshape(-1, 2, *spatial_shape))

    model = FlatSource().eval()
    path = tmp_path / "flattened.onnx"
    torchscript_export(model, torch.zeros(1, 2 * math.prod(spatial_shape)), str(path), opset_version=17,
        do_constant_folding=False, input_names=["grids"], output_names=["predictions"],
        dynamic_axes={"grids": {0: "batch"}, "predictions": {0: "batch"}})
    return parameters, source, path.read_bytes()


def test_explicit_flat_mapping_preserves_cnn_state_and_channel_first_layout(tmp_path):
    parameters, source, raw = flattened_source(tmp_path)
    mapping, state = map_cnn_weights(raw, parameters, normalization_wrapper=True, flattened_input=True)
    assert mapping["contract"] == "onnx-controlled-cnn-flat-normalized-v1"
    assert mapping["input_layout"]["policy"] == "flat_channel_first_c_order"
    assert mapping["input_layout"]["grid_shape"] == [2, 4, 4]
    assert mapping["input_layout"]["flat_width"] == 32
    assert mapping["input_layout"]["reshape_shape"] == [-1, 2, 4, 4]
    assert mapping["normalization"]["input_mean"] == [2., -3.]
    assert not mapping["training_ready"]
    assert set(state) == set(source.regressor.state_dict())
    assert all(torch.equal(value, source.regressor.state_dict()[key]) for key, value in state.items())
    assert (tmp_path / "flattened.onnx").read_bytes() == raw


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("batch_norm", [False, True])
def test_flat_onnx_predictions_match_fixed_statistics_mapped_cnn(tmp_path, dimension, batch_norm):
    parameters, _, raw = flattened_source(tmp_path, dimension, batch_norm)
    rng = torch.get_rng_state().clone()
    mapping, evidence = verify_initial_equivalence(raw, parameters, normalization_wrapper=True, flattened_input=True)
    assert evidence["contract"] == "onnx-cnn-flat-normalized-initial-equivalence-v1"
    assert evidence["initial_equivalence_status"] == "passed" and not evidence["training_ready"]
    assert evidence["mapping_sha256"] == mapping["mapping_sha256"]
    assert evidence["input_layout"] == mapping["input_layout"]
    width = {1: 8, 2: 32, 3: 128}[dimension]
    assert [item["shape"] for item in evidence["cases"]] == [[1, width], [1, width], [1, width], [2, width]]
    assert evidence["max_scaled_error"] <= 1.
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("storage", ["constant", "initializer"])
def test_shape_source_alias_is_consumed_and_bound(tmp_path, storage):
    parameters, _, raw = flattened_source(tmp_path)
    proto = onnx.load_model_from_string(raw)
    constant = proto.graph.node[0]
    name = constant.output[0]
    if storage == "initializer":
        tensor = onnx.TensorProto()
        tensor.CopyFrom(constant.attribute[0].t)
        tensor.name = name
        proto.graph.initializer.append(tensor)
        del proto.graph.node[0]
    reshape = next(node for node in proto.graph.node if node.op_type == "Reshape")
    reshape.input[1] = "shape-alias"
    proto.graph.node.insert(1 if storage == "constant" else 0, helper.make_node("Identity", [name], ["shape-alias"]))
    mapping, evidence = verify_initial_equivalence(proto.SerializeToString(), parameters,
        normalization_wrapper=True, flattened_input=True)
    assert mapping["input_layout"]["shape_source_type"] == storage
    assert mapping["input_layout"]["shape_source"] == name
    assert evidence["initial_equivalence_status"] == "passed"


@pytest.mark.parametrize("batch", [1, 2])
def test_nonsquare_spatial_axes_and_fixed_batch_are_not_reinterpreted(tmp_path, batch):
    parameters, _, raw = flattened_source(tmp_path, spatial_shape=[3, 5])
    proto = onnx.load_model_from_string(raw)
    for value in (proto.graph.input[0], proto.graph.output[0]):
        value.type.tensor_type.shape.dim[0].dim_value = batch
    mapping, evidence = verify_initial_equivalence(proto.SerializeToString(), parameters,
        normalization_wrapper=True, flattened_input=True)
    assert mapping["input_layout"]["grid_shape"] == [2, 3, 5]
    assert all(case["shape"] == [batch, 30] for case in evidence["cases"])


@pytest.mark.parametrize("fault", ["same_size_wrong_axes", "channel_swap", "zero_batch", "fixed_reshape_batch",
    "multiple_inferred", "integer_type", "matrix_shape", "allowzero", "dynamic_shape", "transpose",
    "input_width", "output_batch", "unused_constant", "unused_initializer"])
def test_flat_layout_mismatches_and_unapproved_nodes_are_rejected(tmp_path, fault):
    parameters, _, raw = flattened_source(tmp_path, spatial_shape=[3, 5])
    proto = onnx.load_model_from_string(raw)
    constant = proto.graph.node[0]
    reshape = proto.graph.node[1]
    values = np.array([-1, 2, 3, 5], dtype=np.int64)
    changes = {"same_size_wrong_axes": [-1, 2, 5, 3], "channel_swap": [-1, 3, 2, 5],
               "zero_batch": [0, 2, 3, 5], "fixed_reshape_batch": [1, 2, 3, 5],
               "multiple_inferred": [-1, 2, -1, 5]}
    if fault in changes:
        values = np.array(changes[fault], dtype=np.int64)
    elif fault == "integer_type":
        values = values.astype(np.float32)
    elif fault == "matrix_shape":
        values = values.reshape(1, 4)
    constant.attribute[0].t.CopyFrom(numpy_helper.from_array(values))
    if fault == "allowzero":
        reshape.attribute[0].i = 1
    elif fault == "dynamic_shape":
        constant.CopyFrom(helper.make_node("Shape", ["grids"], [constant.output[0]]))
    elif fault == "transpose":
        output = reshape.output[0]
        next(node for node in proto.graph.node if node.op_type == "Sub").input[0] = "transposed"
        proto.graph.node.insert(2, helper.make_node("Transpose", [output], ["transposed"], perm=[0, 1, 3, 2]))
    elif fault == "input_width":
        proto.graph.input[0].type.tensor_type.shape.dim[1].dim_value = 29
    elif fault == "output_batch":
        proto.graph.output[0].type.tensor_type.shape.dim[0].dim_value = 2
    elif fault == "unused_constant":
        proto.graph.node.append(helper.make_node("Constant", [], ["unused"], value=numpy_helper.from_array(values)))
    elif fault == "unused_initializer":
        proto.graph.initializer.append(numpy_helper.from_array(values, "unused"))
    with pytest.raises(OnnxImportError):
        map_cnn_weights(proto.SerializeToString(), parameters, normalization_wrapper=True, flattened_input=True)


@pytest.mark.parametrize("mode", [None, 1, "true"])
def test_flat_mode_requires_an_explicit_boolean_before_source_reading(mode):
    with pytest.raises(OnnxImportError, match="显式布尔"):
        map_cnn_weights(b"not-a-model", {}, normalization_wrapper=True, flattened_input=mode)


def test_flat_mapping_is_not_an_implicit_grid_or_raw_mode(tmp_path):
    parameters, _, raw = flattened_source(tmp_path)
    for options in ({}, {"normalization_wrapper": True}, {"flattened_input": True}):
        with pytest.raises(OnnxImportError):
            map_cnn_weights(raw, parameters, **options)
    _, _, grid = normalized_source(tmp_path)
    with pytest.raises(OnnxImportError):
        map_cnn_weights(grid, parameters, normalization_wrapper=True, flattened_input=True)


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_real_current_training_export_can_be_mapped_without_retraining_it(tmp_path, dimension):
    from dsnnml.service.cnn_execution import execute_cnn_field
    from dsnnml.training.onnx_initialization import build_initialization
    from tests.service.test_cnn_onnx_initialization import context_for
    from tests.training.test_onnx_cnn_mapping import export, target
    from tests.training.test_onnx_training_probe import dataset

    parameters = target(dimension, batch_norm=False)
    _, raw = export(tmp_path, parameters)
    data, probe = dataset(tmp_path, parameters)
    package, manifest = build_initialization(raw, parameters, data, probe, tmp_path)
    result = execute_cnn_field(context_for(tmp_path, (package, manifest, parameters)))
    delivered = Path(result.artifacts["model"]).read_bytes()
    saved = torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    mapping, evidence = verify_initial_equivalence(delivered, parameters,
        normalization_wrapper=True, flattened_input=True)
    _, state = map_cnn_weights(delivered, parameters, normalization_wrapper=True, flattened_input=True)
    assert set(state) == set(saved["state_dict"])
    assert all(torch.equal(value, saved["state_dict"][name]) for name, value in state.items())
    for key in ("input_mean", "input_scale", "output_mean", "output_scale"):
        assert mapping["normalization"][key] == saved[key].tolist()
    assert evidence["initial_equivalence_status"] == "passed"
    assert Path(result.artifacts["model"]).read_bytes() == delivered
