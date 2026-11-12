"""Fixed modal MLP shape/parameter explanation matches actual leaf modules."""

import copy
import json
from pathlib import Path

import pytest

from dsnnml.domain.modal_parameters import modal_dimensions_valid
from dsnnml.domain.model_shapes import infer_model_shapes


@pytest.mark.parametrize("low,rank,hidden", [(1, 3, 4), (2, 7, 1), (1, 2, 64), (511, 512, 1024)])
@pytest.mark.parametrize("sequence", [False, True])
def test_actual_leaf_shapes_counts_and_no_buffers(low, rank, hidden, sequence):
    import torch

    from dsnnml.models.transition_layer import ModalTruncationCompensator

    params = dict(n_low=low, hidden=hidden)
    dims = dict(batch=2, pod_modes=rank, features=rank)
    if sequence:
        dims["sequence_length"] = 3
    before = copy.deepcopy((params, dims))
    result = infer_model_shapes("ModalTruncationCompensator", params, dims)
    assert result["valid"] and result["shape_status"] == "exact", result
    model = ModalTruncationCompensator(low, rank - low, hidden).eval()
    captured = []
    handles = []
    for name, module in model.named_modules():
        if name and not list(module.children()):
            def hook(layer, args, output, path=name):
                captured.append((path, type(layer).__name__, list(args[0].shape), list(output.shape),
                                 sum(v.numel() for v in layer.parameters())))
            handles.append(module.register_forward_hook(hook))
    try:
        with torch.no_grad():
            actual = model(torch.ones(*result["input_shapes"]["low_coefficients"]))
    finally:
        for handle in handles:
            handle.remove()
    assert captured == [(r["module_path"], r["operation"], r["input_shape"], r["output_shape"], r["parameter_count"]) for r in result["layers"]]
    assert result["parameter_count"] == sum(v.numel() for v in model.parameters())
    shapes = {k: v for row in result["layers"] for k, v in row.get("parameter_shapes", {}).items()}
    assert shapes == {k: list(v.shape) for k, v in model.named_parameters()}
    assert result["output_shapes"] == dict(high_coefficients=list(actual.shape))
    assert not list(model.buffers()) and result["buffer_shapes"] == {}
    assert (params, dims) == before


def test_unknown_rank_keeps_head_and_count_unknown_and_defaults_shared():
    result = infer_model_shapes("ModalTruncationCompensator", dict(n_low=2), dict(features=5, sequence_length="T"))
    assert result["valid"] and result["input_shapes"]["low_coefficients"] == ["B", "T", 2]
    assert result["output_shapes"]["high_coefficients"] == ["B", "T", "Q"]
    assert result["shape_status"] == "data_dependent" and result["parameter_count"] is None
    assert result["layers"][0]["parameter_count"] == 192
    assert result["layers"][2]["parameter_count"] == 4160
    assert result["layers"][4]["parameter_count"] is None
    assert result["layers"][4]["parameter_shapes"]["net.4.weight"] == ["Q", 64]
    assert "R≤5" in result["data_dependencies"]["R"] and "Q≤3" in result["data_dependencies"]["Q"]
    known = infer_model_shapes("ModalTruncationCompensator", dict(n_low=2), dict(pod_modes=5))
    assert known["parameter_count"] == 4547 and known["shape_status"] == "symbolic"


@pytest.mark.parametrize("params,dims,mode,field", [
    ({}, {}, "forward", "parameters.n_low"),
    ({"n_low": True}, {}, "forward", "parameters.n_low"),
    ({"n_low": 512}, {}, "forward", "parameters.n_low"),
    ({"n_low": 1, "hidden": 0}, {}, "forward", "parameters.hidden"),
    ({"n_low": 1, "hidden": 1025}, {}, "forward", "parameters.hidden"),
    ({"n_low": 1, "hidden": "4"}, {}, "forward", "parameters.hidden"),
    ({"n_low": 1, "n_high": 2}, {}, "forward", "parameters.n_high"),
    ({"n_low": 1, "component_definition": {}}, {}, "forward", "parameters.component_definition"),
    ({"n_low": 1, "epochs": 1}, {}, "forward", "parameters.epochs"),
    ({"n_low": 2}, {"pod_modes": 2}, "forward", "task_dimensions.pod_modes"),
    ({"n_low": 1}, {"pod_modes": 513}, "forward", "task_dimensions.pod_modes"),
    ({"n_low": 1}, {"pod_modes": True}, "forward", "task_dimensions.pod_modes"),
    ({"n_low": 1}, {"pod_modes": 4, "features": 3}, "forward", "task_dimensions.pod_modes"),
    ({"n_low": 1}, {"features": 4097}, "forward", "task_dimensions.features"),
    ({"n_low": 2}, {"features": 2}, "forward", "task_dimensions.features"),
    ({"n_low": 1}, {"sequence_length": 0}, "forward", "task_dimensions.sequence_length"),
    ({"n_low": 1}, {"batch": True}, "forward", "task_dimensions.batch"),
    ({"n_low": 1}, {"state_dim": 2}, "forward", "task_dimensions"),
    ({"n_low": 1}, {}, "step", "mode"),
])
def test_unsupported_or_conflicting_inputs(params, dims, mode, field):
    result = infer_model_shapes("ModalTruncationCompensator", params, dims, mode=mode)
    assert not result["valid"] and result["error_items"][0]["field"] == field


def test_shared_dimension_contract_and_published_requests():
    for low, rank, features, expected in ((1, 2, 2, True), (511, 512, 4096, True),
        (1, 2, 1, False), (1, 513, 1024, False), (0, 2, 3, False), (1, 2, 4097, False), (True, 2, 2, False)):
        assert modal_dimensions_valid(low, rank, features) is expected
    for name in ("modal_shape_request.json", "modal_unknown_shape_request.json"):
        body = json.loads((Path(__file__).resolve().parents[2] / "examples/api_integration" / name).read_text(encoding="utf-8"))
        result = infer_model_shapes(body["component"], body["parameters"], body["task_dimensions"], mode=body["mode"])
        assert result["valid"]
