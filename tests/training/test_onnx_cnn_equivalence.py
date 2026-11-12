"""Tiny CPU forward comparisons, no gradient updates or data-set consumption."""

import hashlib

import onnx  # noqa: F401 -- Windows native import ordering
import pytest
import torch

from dsnnml.service.onnx_import_preview import inspect_local_onnx
from dsnnml.training.onnx_cnn_equivalence import probe_plan, verify_initial_equivalence
from dsnnml.training.onnx_import import OnnxImportError
from tests.training.test_onnx_cnn_mapping import export, target


@pytest.mark.parametrize("dimension", [1, 2, 3])
@pytest.mark.parametrize("batch_norm", [False, True])
def test_actual_onnx_and_mapped_outputs_match_without_training(tmp_path, monkeypatch, dimension, batch_norm):
    parameters = target(dimension, batch_norm)
    _, raw = export(tmp_path, parameters)
    rng = torch.get_rng_state().clone()
    def forbidden(*args, **kwargs):
        pytest.fail("initial equivalence must not update weights")
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    monkeypatch.setattr(torch.Tensor, "backward", forbidden)
    mapping, result = verify_initial_equivalence(raw, parameters)
    assert result["initial_equivalence_status"] == "passed" and not result["training_ready"]
    assert len(result["cases"]) == 4 and result["max_scaled_error"] <= 1.
    assert result["cases"][-1]["shape"][0] == 2
    assert result["mapping_sha256"] == mapping["mapping_sha256"]
    assert torch.equal(rng, torch.get_rng_state())
    assert (tmp_path / "input.onnx").read_bytes() == raw


def test_real_isolated_initial_equivalence_report(tmp_path):
    parameters = target(2, True)
    _, raw = export(tmp_path, parameters)
    report = inspect_local_onnx(tmp_path / "input.onnx", hashlib.sha256(raw).hexdigest(),
                                target=parameters, verify_equivalence=True)
    assert report["equivalence"]["initial_equivalence_status"] == "passed"
    assert not report["training_ready"] and "initial_equivalence" not in report["pending_checks"]
    assert "isolated_training_probe" in report["pending_checks"]


@pytest.mark.parametrize("fault,code", [("nan", "ONNX_EQUIVALENCE_OUTPUT_INVALID"),
    ("shape", "ONNX_EQUIVALENCE_OUTPUT_INVALID"), ("mismatch", "ONNX_EQUIVALENCE_MISMATCH"),
    ("provider", "ONNX_PROBE_RUNTIME"), ("crash", "ONNX_PROBE_RUNTIME")])
def test_bad_runtime_result_cannot_produce_passed_evidence(tmp_path, monkeypatch, fault, code):
    import numpy as np
    import onnxruntime as ort

    parameters = target()
    _, raw = export(tmp_path, parameters)
    class BrokenSession:
        def __init__(self, *args, **kwargs):
            if fault == "crash":
                raise RuntimeError("private runtime error")
        def disable_fallback(self):
            pass
        def get_providers(self):
            return ["CUDAExecutionProvider"] if fault == "provider" else ["CPUExecutionProvider"]
        def run(self, names, values):
            return [np.full((1, 3 if fault == "shape" else 2),
                            float("nan") if fault == "nan" else 1000., dtype=np.float32)]
    monkeypatch.setattr(ort, "InferenceSession", BrokenSession)
    with pytest.raises(OnnxImportError) as error:
        verify_initial_equivalence(raw, parameters)
    assert error.value.code == code and "private" not in str(error.value)


@pytest.mark.parametrize("fault", ["batch", "elements", "work"])
def test_probe_budget_rejects_before_forward(fault):
    parameters = target()
    shape = ["batch", 2, 4, 4]
    if fault == "batch":
        shape[0] = 3
    elif fault == "elements":
        parameters.update(grid_height=2048, grid_width=2048)
    else:
        parameters.update(grid_height=100, grid_width=100)
        parameters["component_definition"]["architecture"]["blocks"][0]["out_channels"] = 512
    with pytest.raises(OnnxImportError) as error:
        probe_plan(parameters, shape)
    assert error.value.code == "ONNX_PROBE_BUDGET"


def test_nontrivial_batch_norm_statistics_and_counter_reinitialization(tmp_path):
    parameters = target(batch_norm=True)
    def initialize(network):
        with torch.no_grad():
            for module in network.modules():
                if isinstance(module, torch.nn.BatchNorm2d):
                    module.weight.fill_(1.7)
                    module.bias.fill_(-.2)
                    module.running_mean.copy_(torch.linspace(-1., 1., module.num_features))
                    module.running_var.copy_(torch.linspace(.5, 2., module.num_features))
                    module.num_batches_tracked.fill_(7)
    _, raw = export(tmp_path, parameters, initialize=initialize)
    mapping, report = verify_initial_equivalence(raw, parameters)
    assert report["initial_equivalence_status"] == "passed"
    assert any(b["transform"] == "new_zero_counter" for b in mapping["bindings"])


def test_fixed_batch_and_global_max_pool_are_compared(tmp_path):
    from dsnnml.domain.cnn_architecture import validate_cnn_definition

    parameters = target()
    _, raw = export(tmp_path, parameters)
    proto = onnx.ModelProto()
    proto.ParseFromString(raw)
    next(n for n in proto.graph.node if n.op_type == "GlobalAveragePool").op_type = "GlobalMaxPool"
    for value in [proto.graph.input[0], proto.graph.output[0]]:
        value.type.tensor_type.shape.dim[0].dim_value = 1
    definition = parameters["component_definition"]
    definition.pop("definition_sha256")
    definition["architecture"]["global_pool"] = "max"
    parameters["component_definition"] = validate_cnn_definition(definition, require_digest=False)
    _, report = verify_initial_equivalence(proto.SerializeToString(), parameters)
    assert report["plan"]["batches"] == [1] * 4 and report["initial_equivalence_status"] == "passed"
