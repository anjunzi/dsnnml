"""New searches require complete admission; public recovery remains gated."""

import os

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.anomaly_search import anomaly_search_schema
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.app import create_app
from tests.service.test_anomaly_api import _request
from tests.service.test_anomaly_search_plan import custom_context


@pytest.mark.parametrize("valid", [True, False])
def test_graph_readiness_does_not_bypass_order_admission(tmp_path, valid):
    body = _request(tmp_path / "not-read.npz")
    parameters = body["recipe_snapshot"]["nodes"][0]["parameters"]
    parameters["hpo"] = dict(search_space={"lr": [.001]}, max_trials=1, timeout_seconds=30, seed=42)
    if not valid:
        parameters["hpo"]["max_trials"] = 17
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        report = client.post("/model-graphs/validate", json={"graph": body["recipe_snapshot"]}).json()
        assert report["valid"] is True
        assert report["production_ready"] is (valid and os.name == "nt")
        if valid and os.name != "nt":
            assert report["readiness_error_items"][0]["code"] == "GRAPH_NOT_PRODUCTION_READY"
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] in {"PRODUCTION_ORDER_INVALID", "GRAPH_NOT_PRODUCTION_READY"}
        assert client.get("/jobs").json()["jobs"] == []


def test_custom_search_compiles_internally_without_flattening_definition(tmp_path):
    body = _request(tmp_path / "unused.npz")
    body["recipe_snapshot"]["nodes"][0]["parameters"] = custom_context().parameters
    graph = ModelGraph.from_dict(body["recipe_snapshot"])
    profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    assert profile.graph.nodes[0].parameters == custom_context().parameters


def test_schema_describes_supported_finite_search_only():
    schema = anomaly_search_schema()
    assert schema["additionalProperties"] is False
    assert set(schema["required"]) == set(schema["properties"])
    assert "workers" not in schema["properties"]
    assert schema["properties"]["max_trials"]["maximum"] == 16
    assert "threshold_quantile" not in schema["properties"]["search_space"]["properties"]
