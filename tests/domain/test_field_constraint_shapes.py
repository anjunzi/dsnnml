"""Scalar regularization reports match existing numerical loss and gradients."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest

from dsnnml.domain.field_constraint_shapes import field_constraint_shapes
from dsnnml.domain.graph_shapes import infer_graph_shapes
from tests.domain.test_graph_shapes import graph


def request(equations=None, rings=2, sectors=3, batch=3):
    raw = graph(physics=True)
    raw["nodes"][1]["parameters"].update(n_rings=rings, n_sectors=sectors)
    raw["nodes"][-1]["parameters"].update(equations=equations or ["mass_conservation", "momentum_conservation"], lambda_pde=.3)
    return dict(graph=raw, task_dimensions={"batch": batch})


def infer(body):
    return infer_graph_shapes(body["graph"], body.get("task_dimensions"), body.get("input_shapes"))


def replay(report, fields, weights, adjacency, weight):
    import torch

    values = {"input_shapes.field": fields, "buffer_shapes.area_weights": weights,
              "buffer_shapes.adjacency": adjacency, "buffer_shapes.lambda_pde": fields.new_tensor(weight)}
    for layer in report["layers"]:
        source = values[layer["input_source"]]
        side = {key: values[ref] for key, ref in layer["side_input_sources"].items()}
        assert list(source.shape) == layer["input_shape"]
        assert {k: list(v.shape) for k, v in side.items()} == layer["side_input_shapes"]
        operation = layer["operation"]
        if operation == "MatchFieldDeviceAndDtype":
            result = source.to(device=fields.device, dtype=fields.dtype)
        elif operation == "MultiplyAreaWeights":
            result = source * side["weights"]
        elif operation == "SumFieldAxis":
            result = source.sum(dim=-1)
        elif operation in {"SquareNetDeviation", "SquareLaplacian"}:
            result = source.pow(2)
        elif operation == "MeanBatch":
            result = source.mean()
        elif operation == "TransposeAdjacency":
            result = source.t()
        elif operation == "MatmulNeighborhoodMean":
            result = source @ side["adjacency_transpose"]
        elif operation == "SubtractNeighborhoodMean":
            result = source - side["neighborhood_mean"]
        elif operation == "StackResidualScalars":
            result = torch.stack([source, *side.values()])
        elif operation == "SumResiduals":
            result = source.sum()
        elif operation == "MultiplyFixedWeight":
            result = source * side["weight"]
        else:
            pytest.fail(operation)
        assert list(result.shape) == layer["output_shape"]
        assert layer["parameter_count"] == 0 and layer["operation_kind"] == "functional"
        values[f"layers[{layer['index']}].output_shape"] = result
    return {name: values[ref] for name, ref in report["output_sources"].items()}


@pytest.mark.parametrize("equations", [["mass_conservation"], ["momentum_conservation"], ["momentum_smoothness"],
    ["mass_conservation", "momentum_conservation"], ["momentum_smoothness", "mass_conservation"]])
@pytest.mark.parametrize("rings,sectors,batch", [(1, 1, 1), (2, 2, 3), (2, 3, 2)])
def test_actual_residual_shapes_values_and_gradients(equations, rings, sectors, batch):
    import torch

    from dsnnml.models.gnn_topology import build_annulus_graph
    from dsnnml.training.distortion_data import area_weights
    from dsnnml.training.fixed_field_physics import FixedFieldPhysics

    body = request(equations, rings, sectors, batch)
    body["graph"]["nodes"][0]["parameters"]["n_modes"] = 1
    report = infer(body)
    assert report["valid"], report
    details = report["constraints"][0]["calculation"]
    width = rings * sectors
    fields = (torch.arange(batch * width, dtype=torch.float32).reshape(batch, width) / 5 + .7).requires_grad_(True)
    before = fields.detach().clone()
    rules = FixedFieldPhysics(dict(enabled=True, equations=equations, lambda_pde=.3), n_rings=rings, n_sectors=sectors, n_vars=1)
    actual = rules.loss(fields)
    weights = area_weights(rings, sectors)
    weights = weights / weights.sum()
    adjacency = build_annulus_graph(rings, sectors).adjacency
    values = replay(details, fields, weights, adjacency, .3)
    assert details["residual_names"] == list(actual.residuals)
    for name, value in {**actual.residuals, "unweighted": actual.unweighted, "weighted": actual.weighted}.items():
        torch.testing.assert_close(values[name], value, rtol=0, atol=0)
        assert details["output_shapes"][name] == list(value.shape) == []
    gradient = torch.autograd.grad(values["weighted"], fields, retain_graph=True)[0]
    expected = torch.autograd.grad(actual.weighted, fields)[0]
    torch.testing.assert_close(gradient, expected, rtol=0, atol=0)
    assert torch.equal(fields, before)
    assert details["parameter_count"] == 0 and not details["operators_verified"]
    assert len(report["nodes"]) == 3 and len(report["edges"]) == 2
    assert report["output_shapes"] == {"reconstructed_field": [batch, width]}


def test_symbolic_shapes_do_not_materialize_operators_or_change_network_count():
    body = request(batch="B", rings=32, sectors=32)
    original = copy.deepcopy(body)
    result = infer(body)
    assert result["valid"], result
    detail = result["constraints"][0]["calculation"]
    assert detail["buffer_shapes"] == dict(area_weights=[1024], adjacency=[1024, 1024], lambda_pde=[])
    assert detail["input_shapes"] == {"field": ["B", 1024]}
    assert result["parameter_count"] == result["nodes"][1]["call"]["parameter_count"]
    assert body == original
    body["graph"]["nodes"][1]["parameters"]["n_sectors"] = 33
    assert not infer(body)["valid"]


def test_internal_operator_budget_does_not_expand_graph_topology_limit():
    spec = dict(equations=["mass_conservation"], lambda_pde=.1)
    report = field_constraint_shapes(spec, batch="B", n_rings=32, n_sectors=64, source_field="parameters")
    assert report["buffer_shapes"]["adjacency"] == [2048, 2048]
    with pytest.raises(ValueError, match="topology"):
        field_constraint_shapes(spec, batch="B", n_rings=32, n_sectors=65, source_field="parameters")


@pytest.mark.parametrize("change", [dict(equations=["momentum_smoothness", "momentum_conservation"]),
    dict(equations=["unknown"]), dict(lambda_pde=0), dict(lambda_pde=True), dict(weight_strategy="gradnorm")])
def test_invalid_rules_are_not_silently_dropped(change):
    body = request()
    body["graph"]["nodes"][-1]["parameters"].update(change)
    report = infer(body)
    assert not report["valid"] and report["error_items"]


def test_no_numeric_imports():
    script = '''
import builtins,json,sys
original=builtins.__import__
def checked(name,*args,**kwargs):
    if name.split('.')[0] in {'numpy','torch','scipy'}:
        raise ModuleNotFoundError(name=name)
    return original(name,*args,**kwargs)
builtins.__import__=checked
from dsnnml.domain.graph_shapes import infer_graph_shapes
b=json.loads(sys.argv[1])
r=infer_graph_shapes(b['graph'],b['task_dimensions'])
assert r['valid'],r
assert r['constraints'][0]['calculation']['operators_verified'] is False
assert not {'numpy','torch','scipy'} & set(sys.modules)
'''
    proc = subprocess.run([sys.executable, "-B", "-c", script, json.dumps(request())], capture_output=True, text=True, timeout=30)
    assert proc.returncode == 0, proc.stderr


def test_published_example_retains_training_branch_not_inference_node():
    path = Path(__file__).resolve().parents[2] / "examples/api_integration/field_constraint_shape_request.json"
    result = infer(json.loads(path.read_text(encoding="utf-8")))
    assert result["valid"], result
    assert result["output_shapes"] == {"reconstructed_field": [3, 6]}
    calculation = result["constraints"][0]["calculation"]
    assert len(calculation["layers"]) == 17 and calculation["output_shapes"]["weighted"] == []
    assert result["parameter_count"] == result["nodes"][1]["call"]["parameter_count"]
