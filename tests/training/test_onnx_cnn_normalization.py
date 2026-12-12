"""Explicit constant wrapper mapping; no registration, optimizer or training."""
import numpy as np
import onnx
import pytest
import torch

from dsnnml.export.torchscript import torchscript_export
from dsnnml.models.cnn_designed import build_cnn_model
from dsnnml.training.onnx_cnn_equivalence import verify_initial_equivalence
from dsnnml.training.onnx_cnn_mapping import map_cnn_weights
from dsnnml.training.onnx_import import OnnxImportError
from tests.training.test_onnx_cnn_mapping import target


def normalized_source(tmp_path, dimension=2, batch_norm=False, initialize=None):
    parameters = target(dimension, batch_norm)

    class Source(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.regressor = build_cnn_model(parameters)
            shape = (1, 2, *([1] * dimension))
            self.register_buffer("input_mean", torch.tensor([2., -3.]).reshape(shape))
            self.register_buffer("input_scale", torch.tensor([.5, 4.]).reshape(shape))
            self.register_buffer("output_mean", torch.tensor([10., -20.]))
            self.register_buffer("output_scale", torch.tensor([2., .25]))

        def forward(self, values):
            return self.regressor((values - self.input_mean) / self.input_scale) * self.output_scale + self.output_mean

    with torch.random.fork_rng(devices=[]):
        torch.manual_seed(21)
        model = Source().eval()
        if initialize is not None:
            initialize(model.regressor)
        path = tmp_path / "normalized.onnx"
        torchscript_export(model, torch.zeros(1, 2, *([4] * dimension)), str(path), opset_version=17,
            do_constant_folding=False, input_names=["grids"], output_names=["predictions"],
            dynamic_axes={"grids": {0: "batch"}, "predictions": {0: "batch"}})
    return parameters, model, path.read_bytes()


def test_explicit_wrapper_mapping_preserves_source_constants_and_raw_cnn_weights(tmp_path):
    parameters, original, raw = normalized_source(tmp_path)
    rng = torch.get_rng_state().clone()
    report, state = map_cnn_weights(raw, parameters, normalization_wrapper=True)
    assert report["contract"] == "onnx-controlled-cnn-normalized-v1"
    assert report["normalization"]["input_mean"] == [2., -3.]
    assert report["normalization"]["input_scale"] == [.5, 4.]
    assert report["normalization"]["output_mean"] == [10., -20.]
    assert report["normalization"]["output_scale"] == [2., .25]
    assert not report["training_ready"]
    assert set(state) == set(original.regressor.state_dict())
    assert all(torch.equal(value, original.regressor.state_dict()[key]) for key, value in state.items())
    assert torch.equal(rng, torch.get_rng_state())
    # Existing callers must remain closed until initialization/training support is verified.
    with pytest.raises(OnnxImportError):
        map_cnn_weights(raw, parameters)
    assert (tmp_path / "normalized.onnx").read_bytes() == raw


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("batch_norm", [False, True])
def test_source_wrapper_matches_mapped_cpu_predictions_without_training(tmp_path, dimension, batch_norm):
    parameters, _, raw = normalized_source(tmp_path, dimension, batch_norm)
    rng = torch.get_rng_state().clone()
    mapping, evidence = verify_initial_equivalence(raw, parameters, normalization_wrapper=True)
    assert evidence["contract"] == "onnx-cnn-normalized-initial-equivalence-v1"
    assert evidence["initial_equivalence_status"] == "passed" and not evidence["training_ready"]
    assert evidence["mapping_sha256"] == mapping["mapping_sha256"]
    assert len(evidence["cases"]) == 4 and evidence["max_scaled_error"] <= 1.
    assert evidence["cases"][-1]["shape"][0] == 2
    assert torch.equal(rng, torch.get_rng_state())
    with pytest.raises(OnnxImportError):
        verify_initial_equivalence(raw, parameters)


@pytest.mark.parametrize("fault", ["zero_input_scale", "negative_output_scale", "nan", "infinity",
    "input_broadcast", "output_broadcast", "scalar", "integer", "reversed_division",
    "wrong_operator", "missing_output_mean", "unused_constant", "extra_activation"])
def test_noncanonical_or_unsafe_wrapper_is_rejected(tmp_path, fault):
    from onnx import helper, numpy_helper

    parameters, _, raw = normalized_source(tmp_path)
    proto = onnx.load_model_from_string(raw)
    name = "output_scale" if fault == "negative_output_scale" else "input_scale"
    tensor = next(t for t in proto.graph.initializer if t.name == name)
    values = numpy_helper.to_array(tensor).copy()
    if fault == "zero_input_scale":
        values.flat[0] = 0.
    elif fault == "negative_output_scale":
        values.flat[0] = -1.
    elif fault in ("nan", "infinity"):
        values.flat[0] = float("nan" if fault == "nan" else "inf")
    elif fault == "input_broadcast":
        values = values.reshape(2, 1, 1)
    elif fault == "scalar":
        values = np.array(2., dtype=np.float32)
    elif fault == "integer":
        values = values.astype(np.int64)
    tensor.CopyFrom(numpy_helper.from_array(values, name))
    if fault == "output_broadcast":
        tensor = next(t for t in proto.graph.initializer if t.name == "output_mean")
        tensor.CopyFrom(numpy_helper.from_array(numpy_helper.to_array(tensor).reshape(1, 2), tensor.name))
    elif fault == "reversed_division":
        node = next(n for n in proto.graph.node if n.op_type == "Div")
        node.input.reverse()
    elif fault == "wrong_operator":
        next(n for n in proto.graph.node if n.op_type == "Sub").op_type = "Add"
    elif fault == "missing_output_mean":
        proto.graph.node[-1].op_type = "Identity"
        del proto.graph.node[-1].input[1:]
    elif fault == "unused_constant":
        proto.graph.initializer.append(numpy_helper.from_array(np.ones(2, dtype=np.float32), "unused"))
    elif fault == "extra_activation":
        output = proto.graph.output[0].name
        proto.graph.node.append(helper.make_node("Relu", [output], ["changed-output"]))
        proto.graph.output[0].name = "changed-output"
    with pytest.raises(OnnxImportError):
        map_cnn_weights(proto.SerializeToString(), parameters, normalization_wrapper=True)


def test_constants_are_identity_bound_without_altering_regressor_weights(tmp_path):
    from onnx import numpy_helper

    parameters, _, raw = normalized_source(tmp_path)
    first, first_state = map_cnn_weights(raw, parameters, normalization_wrapper=True)
    proto = onnx.load_model_from_string(raw)
    tensor = next(t for t in proto.graph.initializer if t.name == "input_mean")
    tensor.CopyFrom(numpy_helper.from_array(np.array([3., -3.], dtype=np.float32).reshape(1, 2, 1, 1), tensor.name))
    second, second_state = map_cnn_weights(proto.SerializeToString(), parameters, normalization_wrapper=True)
    assert first["source_sha256"] != second["source_sha256"]
    assert first["mapping_sha256"] != second["mapping_sha256"]
    assert first["mapped_state_sha256"] == second["mapped_state_sha256"]
    assert all(torch.equal(value, second_state[key]) for key, value in first_state.items())
