"""Training declarations must not overstate initialization or parent eligibility."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.training_capabilities import training_capabilities
from dsnnml.service.app import create_app
from dsnnml.service.schemas import (
    IncrementalCandidateSubmit,
    JobRetryRequest,
    ProductionOrderSubmit,
    RetrainRequest,
)

ROOT = Path(__file__).resolve().parents[2]


def modes(payload):
    return {item["operation"]: item for item in payload["modes"]}


def test_service_catalog_matches_real_request_fields_and_is_not_eligibility():
    payload = training_capabilities()
    assert payload["scope"] == "service"
    assert payload["parent_eligibility"] == "not_evaluated"
    operations = modes(payload)
    assert set(operations) == {"new_training", "retrain", "retry", "fine_tune"}
    assert operations["new_training"]["initialization"] == "runtime_policy"
    assert operations["retrain"]["status"] == "conditional"
    assert operations["retrain"]["endpoint"] == "POST /jobs/{job_id}/retrain"
    for operation, model in (
        ("new_training", ProductionOrderSubmit), ("retry", JobRetryRequest),
        ("fine_tune", IncrementalCandidateSubmit), ("retrain", RetrainRequest),
    ):
        assert set(operations[operation]["editable_fields"]) == set(model.model_fields)
        assert operations[operation]["status"] == "conditional"
    assert operations["retry"]["reason_code"] == "FAILED_RUN_REQUIRED"


@pytest.mark.parametrize("path", sorted((ROOT / "sample_data").rglob("production_order*.json")),
                         ids=lambda path: path.parent.name + "/" + path.name)
def test_graph_specific_declarations_for_all_shipped_orders(tmp_path, path):
    request = json.loads(path.read_text(encoding="utf-8"))
    graph = request["recipe_snapshot"]
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        result = client.post("/model-graphs/validate", json={"graph": graph}).json()
        assert result["production_ready"], result
        capability = result["training_capabilities"]
        assert capability["scope"] == "graph"
        assert capability["parent_eligibility"] == "not_evaluated"
        operations = modes(capability)
        is_cnn = len(graph["nodes"]) == 1 and graph["nodes"][0]["component"] == "CNNFieldEncoder"
        is_lstm = len(graph["nodes"]) == 1 and graph["nodes"][0]["component"] == "LSTMBlackbox"
        is_anomaly = len(graph["nodes"]) == 1 and graph["nodes"][0]["component"] == "TransformerAnomalyDetector"
        components = {node["component"] for node in graph["nodes"]}
        is_field = (len(graph["nodes"]) in (3, 4) and components in (
            {"PODReducer", "GNNTopologyModel", "PODDecoder"}, {"PODReducer", "GNNTopologyModel", "PODDecoder", "PINNConstraint"}))
        is_temporal = result["execution_shape"] == "same_grid_temporal_v1"
        assert operations["fine_tune"]["status"] == ("conditional" if is_cnn or is_lstm or is_anomaly or is_field or is_temporal else "unsupported")
        if not (is_cnn or is_lstm or is_anomaly or is_field or is_temporal):
            assert operations["fine_tune"]["endpoint"] is None
        if is_anomaly:
            frozen = operations["fine_tune"]["frozen_fields"]
            assert {"window", "threshold_quantile", "calibration_policy"} <= set(frozen)
            assert "grid_shape" not in frozen
        if is_field:
            assert "physics_rules_and_weight" in operations["fine_tune"]["frozen_fields"]
        if is_temporal:
            assert {"coefficient_normalization", "sampling_interval", "point_order"} <= set(operations["fine_tune"]["frozen_fields"])
        unsupported = result["execution_shape"] in {"same_grid_temporal_v1", "joint_temporal_v1", "sac_simulation_v1"}
        assert operations["retrain"]["status"] == ("unsupported" if unsupported else "conditional")
        assert client.get("/jobs").json()["jobs"] == []


def test_hpo_cnn_cannot_advertise_fine_tuning(tmp_path):
    request = json.loads((ROOT / "sample_data/minimal_cnn_field/production_order.local.json").read_text(encoding="utf-8"))
    graph = request["recipe_snapshot"]
    graph["nodes"][0]["parameters"]["hpo"] = {
        "max_trials": 1, "timeout_seconds": 60, "seed": 42, "search_space": {"lr": [0.001]},
    }
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        result = client.post("/model-graphs/validate", json={"graph": graph}).json()
        assert result["production_ready"], result
        assert modes(result["training_capabilities"])["fine_tune"]["status"] == "unsupported"


def test_invalid_graphs_have_no_training_declaration(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        result = client.post("/model-graphs/validate", json={"graph": {}}).json()
        assert result["valid"] is False
        assert result["training_capabilities"] is None
        graph = {"graph_id": "incomplete", "name": "POD", "nodes": [
            {"node_id": "pod", "component": "PODReducer", "kind": "reduction"},
        ], "output_node": "pod"}
        result = client.post("/model-graphs/validate", json={"graph": graph}).json()
        assert result["valid"] is True and result["production_ready"] is False
        assert result["training_capabilities"] is None


def test_readonly_catalog_and_openapi(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        response = client.get("/capabilities/training-modes")
        assert response.status_code == 200
        assert response.json() == training_capabilities()
        schema = client.get("/openapi.json").json()
        assert "/capabilities/training-modes" in schema["paths"]
        assert "TrainingCapabilities" in schema["components"]["schemas"]
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []
