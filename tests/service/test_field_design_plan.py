"""Read-only composition planning: no training, no change to admission."""
import copy

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.algorithm_definition import validate_algorithm_definition
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.field_design import plan_field_design
from dsnnml.domain.gnn_architecture import STRUCTURAL_FIELDS, validate_gnn_definition
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.app import create_app
from tests.domain.test_algorithm_definition import draft as pod_draft
from tests.domain.test_execution import _recipe
from tests.domain.test_gnn_architecture import draft as gnn_draft


def recipe(modes=None, aggregator="sage"):
    graph, _ = _recipe("field_surrogate_staged.yaml")
    raw = graph.to_dict()
    raw["nodes"] = [n for n in raw["nodes"] if n["component"] != "PINNConstraint"]
    pod, network, _ = raw["nodes"]
    definition = pod_draft("PODReducer")
    definition["configuration"]["n_modes"] = modes
    pod["parameters"] = {"component_definition": validate_algorithm_definition(definition, require_digest=False)}
    for key in STRUCTURAL_FIELDS:
        network["parameters"].pop(key, None)
    network["parameters"].update(n_rings=3, n_sectors=4,
        component_definition=validate_gnn_definition(gnn_draft(aggregator), require_digest=False))
    return raw


@pytest.mark.parametrize("modes", [None, 3])
@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_joint_plan_does_not_mutate_and_supported_graph_compiles(modes, aggregator):
    raw = recipe(modes, aggregator)
    before = copy.deepcopy(raw)
    plan = plan_field_design(raw, 8)
    assert raw == before
    assert plan["pod_modes"] == (modes or 8)
    assert plan["pod_modes_is_upper_bound"] == (modes is None)
    assert plan["field_features"] == 12
    assert plan["network"]["pod_basis_elements"] == 12 * (modes or 8)
    assert plan["ownership"]["candidate_basis_policy"] == "frozen_parent"
    assert plan["production_training_supported"]
    assert "production_training_supported" not in plan["network"]
    graph = ModelGraph.from_dict(raw)
    GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))


@pytest.mark.parametrize("mutation", ["digest", "duplicate", "decoder", "edge", "variables", "n_vars",
                                     "hpo", "parent", "missing", "excess_modes", "bad_type"])
def test_invalid_composition_returns_structured_error(tmp_path, mutation):
    raw = recipe(9 if mutation == "excess_modes" else 3)
    pod, network, decoder = raw["nodes"]
    p = network["parameters"]
    if mutation == "digest":
        pod["parameters"]["component_definition"]["definition_sha256"] = "0" * 64
    elif mutation == "duplicate":
        pod["parameters"]["n_modes"] = 3
    elif mutation == "decoder":
        decoder["parameters"] = {"basis": "external.pt"}
    elif mutation == "edge":
        raw["edges"] = []
    elif mutation == "variables":
        p["field_variables"] = ["x", "x"]
    elif mutation == "n_vars":
        p["n_vars"] = 2
    elif mutation == "hpo":
        p["hpo"] = {}
    elif mutation == "parent":
        p["incremental"] = {}
    elif mutation == "missing":
        p.pop("component_definition")
    elif mutation == "bad_type":
        p["n_rings"] = True
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/composition-designs/pod-gnn/plan", json={"recipe_snapshot": raw, "train_samples": 8})
        assert response.status_code == 200, response.text
        assert not response.json()["valid"]
        assert response.json()["error_items"]
        assert client.get("/jobs").json()["jobs"] == []


def test_http_is_readonly_and_schema_is_explicit(tmp_path, monkeypatch):
    from dsnnml.models.gnn_topology import GNNTopologyModel
    from dsnnml.models.reduction import PODReducer

    def forbidden(*args, **kwargs):
        pytest.fail("planning must not fit or construct a model")

    monkeypatch.setattr(PODReducer, "fit", forbidden)
    monkeypatch.setattr(GNNTopologyModel, "__init__", forbidden)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        body = {"recipe_snapshot": recipe(), "train_samples": 8}
        result = client.post("/composition-designs/pod-gnn/plan", json=body)
        assert result.status_code == 200 and result.json()["valid"], result.text
        assert not result.json()["persisted"] and result.json()["production_training_supported"]
        for invalid in (True, 1, 1.5, "8"):
            assert client.post("/composition-designs/pod-gnn/plan", json=dict(body, train_samples=invalid)).status_code == 422
        assert client.post("/composition-designs/pod-gnn/plan", json=dict(body, train=True)).status_code == 422
        assert client.get("/jobs").json()["jobs"] == []
        schema = client.get("/openapi.json").json()["components"]["schemas"]["FieldDesignPlanRequest"]
        assert all(value.get("description") for value in schema["properties"].values())


def test_preset_graph_still_compiles():
    graph, plan = _recipe("field_surrogate_staged.yaml")
    GraphExecutionProfile.compile(graph, plan)


@pytest.mark.parametrize("value", [None, {}, [None, None, None], "nodes"])
def test_malformed_graph_has_no_server_error(tmp_path, value):
    raw = recipe()
    raw["nodes"] = value
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        result = client.post("/composition-designs/pod-gnn/plan", json={"recipe_snapshot": raw, "train_samples": 8})
        assert result.status_code == 200 and not result.json()["valid"], result.text
