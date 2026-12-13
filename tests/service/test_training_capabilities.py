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
    SACCandidateParameters,
    SACCandidateSubmit,
)

ROOT = Path(__file__).resolve().parents[2]

def _custom_fixed_physics_graph():
    from dsnnml.domain.lstm_architecture import validate_lstm_definition

    definition = validate_lstm_definition({
        "schema_version": "1.0", "component_id": "custom:lstm-description-probe",
        "component_version": "1", "display_name": "说明核对",
        "base_component": "LSTMBlackbox",
        "architecture": {"contract": "lstm-stacked-v1", "hidden_dims": [8, 4], "dropout": 0},
    }, require_digest=False)
    return {"graph_id": "lstm-physics-description", "name": "说明核对", "output_node": "network",
        "nodes": [
            {"node_id": "network", "component": "LSTMBlackbox", "kind": "neural_network",
             "trainable": True, "input_ports": ["training_data"], "output_ports": ["predictions"],
             "parameters": {"input_variables": ["T3"], "output_variables": ["T4"],
                            "component_definition": definition, "seq_len": 2, "epochs": 1, "batch_size": 2}},
            {"node_id": "physics", "component": "PINNConstraint", "kind": "physics_constraint",
             "parameters": {"target_node": "network", "equations": ["temperature_bound"],
                            "lambda_pde": .1, "weight_strategy": "fixed"}}]}



@pytest.mark.parametrize("scope", ["service", "graph", "graph_batch"])
def test_custom_lstm_physics_descriptions_match_readonly_capability(tmp_path, monkeypatch, scope):
    import torch

    def forbidden(*args, **kwargs):
        pytest.fail("capability request must not allocate or run a model")

    app = create_app(jobs_dir=tmp_path, runner=forbidden)
    monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
    with TestClient(app) as client:
        if scope == "service":
            response = client.get("/capabilities/training-modes")
            report = response.json()
        else:
            graph = _custom_fixed_physics_graph()
            if scope == "graph_batch":
                graph["nodes"][0]["parameters"]["checkpoint_interval_batches"] = 1
            response = client.post("/model-graphs/validate", json={"graph": graph})
            body = response.json()
            assert body["valid"] and body["production_ready"], body
            report = body["training_capabilities"]
        assert response.status_code == 200
        assert report["parent_eligibility"] == "not_evaluated"
        candidate = modes(report)["fine_tune"]
        assert candidate["status"] == "conditional"
        assert candidate["endpoint"] == "POST /jobs/{job_id}/candidates"
        text = candidate["reason_zh"] + " ".join(candidate["requirements_zh"])
        assert "自定义LSTM+PINN、动态权重及任意PDE未开放" not in text
        assert "预置/自定义LSTM" in text
        assert "仅CPU" in text and "动态权重及任意PDE未开放" in text
        if scope != "service":
            assert {"parent_recipe", "physics_rules_and_weight", "variable_units"} <= set(candidate["frozen_fields"])
            recovery = report["recovery"]
            assert recovery["checkpoint_eligibility"] == "not_evaluated"
            node = next(item for item in recovery["nodes"] if item["component"] == "LSTMBlackbox")
            assert node["granularities"] == (["completed_batch"] if scope == "graph_batch" else ["completed_epoch"])
            if scope == "graph_batch":
                assert "预置/自定义LSTM" in node["description_zh"]
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []


@pytest.mark.parametrize("key,value", [("lambda_pde", 0), ("weight_strategy", "dynamic"),
                                      ("equations", ["arbitrary_pde"])])
def test_custom_physics_description_does_not_expand_candidate_admission(tmp_path, key, value):
    graph = _custom_fixed_physics_graph()
    graph["nodes"][1]["parameters"][key] = value

    def forbidden(*args, **kwargs):
        pytest.fail("invalid graph declaration must not train")

    with TestClient(create_app(jobs_dir=tmp_path, runner=forbidden)) as client:
        response = client.post("/model-graphs/validate", json={"graph": graph})
        assert response.status_code == 200
        report = response.json()["training_capabilities"]
        if report is not None:
            candidate = modes(report)["fine_tune"]
            assert candidate["status"] == "unsupported"
            assert candidate["endpoint"] is None
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []


@pytest.mark.parametrize("interval", [0, 1])
def test_sac_recovery_description_distinguishes_default_and_completed_step(tmp_path, monkeypatch, interval):
    import torch

    def forbidden(*args, **kwargs):
        pytest.fail("capability request must not allocate or run a model")

    graph = json.loads((ROOT / "sample_data/minimal_sac_simulation/production_order.local.json").read_text(encoding="utf-8"))["recipe_snapshot"]
    graph["nodes"][0]["parameters"]["checkpoint_interval_steps"] = interval
    app = create_app(jobs_dir=tmp_path, runner=forbidden)
    monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
    with TestClient(app) as client:
        response = client.post("/model-graphs/validate", json={"graph": graph})
        assert response.status_code == 200
        body = response.json()
        assert body["production_ready"], body
        recovery = body["training_capabilities"]["recovery"]
        assert recovery["checkpoint_eligibility"] == "not_evaluated"
        node = recovery["nodes"][0]
        assert node["granularities"] == (["completed_step"] if interval else ["completed_episode"])
        assert "仅CPU" in node["description_zh"] or "显式CPU" in node["description_zh"]
        assert "GPU/逐步恢复未开放" not in node["description_zh"]
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []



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
    assert "training_control" in operations["retry"]["frozen_fields"]
    assert "training_control" not in operations["fine_tune"]["editable_fields"]
    for operation in ("new_training", "retrain"):
        requirements = " ".join(operations[operation]["requirements_zh"])
        assert "GET /capabilities/cnn-training-control" in requirements
        assert "字段清单不授予策略资格" in requirements
    assert "新的根预算" in " ".join(operations["retrain"]["requirements_zh"])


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
        if {node["component"] for node in graph["nodes"]} == {"LSTMBlackbox", "PINNConstraint"}:
            from dsnnml.domain.lstm_incremental import lstm_candidate_node
            from dsnnml.domain.model_graph import ModelGraph

            try:
                lstm_candidate_node(ModelGraph.from_dict(graph))
                is_lstm = True
            except ValueError:
                pass
        is_anomaly = len(graph["nodes"]) == 1 and graph["nodes"][0]["component"] == "TransformerAnomalyDetector"
        components = {node["component"] for node in graph["nodes"]}
        is_field = (len(graph["nodes"]) in (3, 4) and components in (
            {"PODReducer", "GNNTopologyModel", "PODDecoder"}, {"PODReducer", "GNNTopologyModel", "PODDecoder", "PINNConstraint"}))
        is_condition_field = components == {"FieldSurrogate"}
        is_joint = components == {"JointTemporalField"}
        is_sac = components == {"SACAgent"}
        is_temporal = result["execution_shape"] == "same_grid_temporal_v1"
        editable = set(operations["fine_tune"]["editable_fields"])
        for field_name, applicable in (
            ("gnn_checkpoint_interval_batches", is_field),
            ("temporal_checkpoint_interval_batches", is_temporal),
            ("joint_checkpoint_interval_batches", is_joint),
        ):
            assert (field_name in editable) == applicable, (path, field_name)
        assert operations["fine_tune"]["status"] == ("conditional" if is_cnn or is_lstm or is_anomaly or is_field or is_temporal or is_condition_field or is_joint or is_sac else "unsupported")
        if not (is_cnn or is_lstm or is_anomaly or is_field or is_temporal or is_condition_field or is_joint or is_sac):
            assert operations["fine_tune"]["endpoint"] is None
        if is_sac:
            assert operations["fine_tune"]["endpoint"] == "POST /jobs/{job_id}/sac-candidates"
            expected_fields = set(SACCandidateSubmit.model_fields) - {"parameters"}
            expected_fields.update("parameters." + name for name in SACCandidateParameters.model_fields)
            assert editable == expected_fields
            assert {"hidden", "component_definition", "gamma", "tau"} <= set(operations["fine_tune"]["frozen_fields"])
        if is_anomaly:
            frozen = operations["fine_tune"]["frozen_fields"]
            assert {"window", "threshold_quantile", "calibration_policy"} <= set(frozen)
            assert "grid_shape" not in frozen
        if is_field:
            assert "physics_rules_and_weight" in operations["fine_tune"]["frozen_fields"]
        if is_temporal:
            assert {"coefficient_normalization", "sampling_interval", "point_order"} <= set(operations["fine_tune"]["frozen_fields"])
        if components == {"ResNet18ImageClassifier"}:
            assert operations["retrain"]["status"] == "conditional"
            assert operations["retrain"]["endpoint"] == "POST /jobs/{job_id}/retrain"
            assert operations["retrain"]["editable_fields"] == operations["new_training"]["editable_fields"]
            assert operations["retrain"]["initialization"] == "fresh"
            for operation in ("retry", "fine_tune"):
                assert operations[operation]["status"] == "unsupported"
                assert operations[operation]["endpoint"] is None
                assert operations[operation]["editable_fields"] == []
            assert set(operations["new_training"]["editable_fields"]) == {
                "name", "recipe_snapshot", "data_bindings", "device", "created_by", "order_id", "idempotency_key",
            }
            assert set(operations["new_training"]["frozen_fields"]) == {
                "initialization_policy", "requested_delivery_format", "delivery_options",
            }
        else:
            assert operations["retrain"]["status"] == "conditional"
            # These are request fields, not graph/runtime/policy admission grants.
            for operation in ("new_training", "retrain"):
                assert "training_control" in operations[operation]["editable_fields"]
                assert "仅受控独立CNN" in " ".join(operations[operation]["requirements_zh"])
            assert "training_control" in operations["retry"]["frozen_fields"]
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
