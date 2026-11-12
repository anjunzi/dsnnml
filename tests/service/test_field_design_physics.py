"""Derived field planning uses the same fixed physics shape as production."""

from copy import deepcopy

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.field_design import plan_field_design
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.app import create_app
from tests.service.test_field_design_plan import recipe as plain_recipe


def recipe(modes=3, aggregator="sage"):
    raw = plain_recipe(modes, aggregator)
    network = next(node for node in raw["nodes"] if node["component"] == "GNNTopologyModel")
    raw["nodes"].insert(0, dict(node_id="physics", component="PINNConstraint", kind="physics_constraint",
        parameters=dict(target_node=network["node_id"], equations=["mass_conservation", "momentum_smoothness"],
                        lambda_pde=.01, weight_strategy="fixed")))
    return raw


@pytest.mark.parametrize("aggregator", ["sage", "gat"])
@pytest.mark.parametrize("modes", [None, 3])
def test_derived_physics_plan_and_compile_share_contract(aggregator, modes):
    raw = recipe(modes, aggregator)
    before = deepcopy(raw)
    result = plan_field_design(raw, 8)
    assert result["physics"] == dict(enabled=True, equations=["mass_conservation", "momentum_smoothness"], lambda_pde=.01)
    assert result["pod_modes"] == (modes or 8)
    assert result["ownership"]["candidate_basis_policy"] == "frozen_parent"
    assert raw == before
    graph = ModelGraph.from_dict(raw)
    assert GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph)).graph_native_explicit_field


@pytest.mark.parametrize("mutation", ["rule", "weight", "target", "dynamic", "duplicate", "multi_variable", "alias_duplicate"])
def test_invalid_physics_rejected_in_planning_and_compilation(mutation):
    raw = recipe()
    physics = raw["nodes"][0]
    if mutation == "rule":
        physics["parameters"]["equations"] = ["custom_pde"]
    elif mutation == "weight":
        physics["parameters"]["lambda_pde"] = 0
    elif mutation == "target":
        physics["parameters"]["target_node"] = "physics"
    elif mutation == "dynamic":
        physics["parameters"]["weight_strategy"] = "gradnorm"
    elif mutation == "duplicate":
        raw["nodes"].append(dict(physics, node_id="extra"))
    elif mutation == "alias_duplicate":
        physics["parameters"]["equations"] = ["momentum_conservation", "momentum_smoothness"]
    else:
        network = next(node for node in raw["nodes"] if node["component"] == "GNNTopologyModel")
        network["parameters"].update(n_vars=2, field_variables=["a", "b"])
    with pytest.raises(ValueError):
        plan_field_design(raw, 8)
    with pytest.raises(ValueError):
        graph = ModelGraph.from_dict(raw)
        GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))


def test_design_catalog_explains_fixed_physics_without_authorizing_arbitrary_rules(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.get("/capabilities/component-designs")
        assert response.status_code == 200, response.text
        catalog = {row["base_component"]: row for row in response.json()["definitions"]}
        for component in ("GNNTopologyModel", "PODReducer"):
            description = catalog[component]["description_zh"]
            assert "单固定单变量场PINNConstraint" in description
            assert "不支持任意PDE" in description
        assert "同网格LSTM组合仍无PINN" in catalog["PODReducer"]["description_zh"]
        body = {"recipe_snapshot": recipe(), "train_samples": 8}
        result = client.post("/composition-designs/pod-gnn/plan", json=body)
        assert result.status_code == 200 and result.json()["valid"], result.text
        assert result.json()["plan"]["physics"]["enabled"]
        assert result.json()["persisted"] is False
        body["recipe_snapshot"]["nodes"][0]["parameters"]["equations"] = ["custom_pde"]
        rejected = client.post("/composition-designs/pod-gnn/plan", json=body)
        assert rejected.status_code == 200 and not rejected.json()["valid"], rejected.text
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []


def test_gnn_plan_schema_keeps_fixed_physics_scope_and_admission_boundary(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        spec = client.get("/openapi.json").json()
        description = spec["components"]["schemas"]["GnnArchitecturePlanResult"]["properties"][
            "production_training_supported"]["description"]
        assert "单固定单变量场PINNConstraint" in description
        assert "不代表" in description and "订单" in description
        assert "无PINN" not in description
        assert client.get("/jobs").json()["jobs"] == []


def test_physics_plan_http_is_readonly(tmp_path, monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("planning cannot allocate a network or fit POD")

    monkeypatch.setattr("dsnnml.models.gnn_topology.GNNTopologyModel.__init__", forbidden)
    monkeypatch.setattr("dsnnml.models.reduction.PODReducer.fit", forbidden)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/composition-designs/pod-gnn/plan", json={"recipe_snapshot": recipe(), "train_samples": 8})
        assert response.status_code == 200 and response.json()["valid"], response.text
        assert not response.json()["persisted"]
        assert response.json()["plan"]["physics"]["enabled"]
        assert response.json()["plan"]["physics"]["equations"] == ["mass_conservation", "momentum_smoothness"]
        schemas = client.get("/openapi.json").json()["components"]["schemas"]
        assert "单固定" in schemas["FieldDesignPlanRequest"]["properties"]["recipe_snapshot"]["description"]
        assert client.get("/jobs").json()["jobs"] == []
