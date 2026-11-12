"""Read-only joint mode declarations; no fit, export or job submission."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.initialization import (
    execution_config_digest,
    initialization_policies,
    validate_initialization,
)
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.domain.recovery_capabilities import recovery_capabilities
from dsnnml.service.app import create_app


def graph():
    return {"graph_id": "joint-temporal-v1", "name": "joint contract", "training_mode": "joint",
        "output_node": "joint", "edges": [], "nodes": [{"node_id": "joint", "component": "JointTemporalField",
        "kind": "neural_network", "trainable": True, "input_ports": ["training_data"],
        "output_ports": ["predictions"], "parameters": {"field_variables": ["pressure"],
        "point_ids": ["a", "b", "c"], "sequence_length": 3, "n_modes": 2, "hidden_dims": [4],
        "decoder_hidden": 4, "epochs": 2}}]}


def test_current_joint_gate_does_not_inherit_temporal_modes():
    model = ModelGraph.from_dict(graph())
    profile = GraphExecutionProfile.compile(model, ExecutionPlanner.build(model))
    assert initialization_policies(profile) == ["runtime_policy", "fresh"]
    order = {"initialization_policy": "fresh", "order_id": "new-order"}
    assert validate_initialization(profile, order) == "fresh"
    assert execution_config_digest(profile, order) == execution_config_digest(profile, dict(order))
    assert execution_config_digest(profile, order) != execution_config_digest(profile, dict(order, order_id="other"))
    node = recovery_capabilities(profile)["nodes"][0]
    assert node["internal_progress_status"] == "conditional" and node["granularities"] == ["completed_epoch"]
    assert "仅CPU" in node["description_zh"]


@pytest.mark.parametrize("change", [{}, {"epochs": 257}, {"batch_size": 1025}, {"decoder_hidden": 257},
    {"hidden_dims": [257]}, {"hidden_dims": [4] * 5}, {"incremental": {}}, {"component_definition": {}}])
def test_http_planning_never_fits_or_constructs_joint_model(tmp_path, monkeypatch, change):
    from dsnnml.models.joint_temporal import JointTemporalField
    from dsnnml.models.reduction import PODReducer
    from dsnnml.training import joint_temporal

    def forbidden(*args, **kwargs):
        pytest.fail("read-only joint contract must not construct or fit")

    monkeypatch.setattr(JointTemporalField, "__init__", forbidden)
    monkeypatch.setattr(PODReducer, "fit", forbidden)
    monkeypatch.setattr(joint_temporal, "fit_joint_temporal", forbidden)
    raw = graph()
    raw["nodes"][0]["parameters"].update(change)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/model-graphs/validate", json={"graph": raw})
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["production_ready"] is (not change), result
        if not change:
            modes = {item["operation"]: item for item in result["training_capabilities"]["modes"]}
            assert modes["retrain"]["status"] == "conditional"
            assert modes["fine_tune"]["status"] == "conditional"
            components = client.get("/capabilities/components").json()["components"]
            joint = next(item for item in components if item["component"] == "JointTemporalField")
            description = joint["node_contracts"][0]["description"]
            assert "CPU完整epoch恢复" in description and "普通成功父" in description
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []
