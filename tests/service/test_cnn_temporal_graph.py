"""Pinned two-node recipe preflight, not production graph execution."""

import copy
import json
import subprocess
import sys
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.cnn_temporal_graph import graph_contract, validate_cnn_temporal_graph
from dsnnml.domain.cnn_temporal_training import training_parameters, training_parameters_schema
from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.app import create_app
from dsnnml.service.cnn_temporal_source_validation import _validate
from tests.service.test_cnn_temporal_source import body, files
from tests.service.test_cnn_temporal_source import source as source
from tests.service.test_cnn_temporal_source import trained_source as trained_source


def recipe(job_id, identity, parameters):
    return {"graph_id": "cnn-temporal-demo", "name": "冻结CNN到LSTM", "training_mode": "staged", "output_node": "lstm",
        "nodes": [
            {"node_id": "cnn", "component": "CNNFieldEncoder", "kind": "neural_network", "trainable": False,
             "input_ports": ["training_data"], "output_ports": ["features"],
             "parameters": {"source_job_id": job_id, "expected_source_identity": identity}},
            {"node_id": "lstm", "component": "LSTMBlackbox", "kind": "neural_network", "trainable": True,
             "input_ports": ["features"], "output_ports": ["predictions"], "parameters": {}}],
        "edges": [{"source_node": "cnn", "source_port": "features", "target_node": "lstm", "target_port": "features"}],
        "metadata": {"cnn_temporal_data": copy.deepcopy(parameters)}}


@pytest.fixture
def request_case(source, tmp_path):
    request = body(tmp_path)
    result = _validate({"parent": str(source), "body": request})
    assert result["valid"], result
    graph = recipe(source.name, result["report"]["source"]["source_identity"], request["parameters"])
    return {"artifact": request["artifact"], "recipe_snapshot": graph}


def test_real_pinned_graph_identity_dimensions_and_no_training(source, request_case, monkeypatch):
    before, rng, original = files(source), torch.get_rng_state().clone(), copy.deepcopy(request_case)
    monkeypatch.setattr(torch.nn.LSTM, "__init__", lambda *a, **k: pytest.fail("preflight constructed LSTM"))
    monkeypatch.setattr(torch.nn.Conv2d, "forward", lambda *a, **k: pytest.fail("preflight performed CNN inference"))
    result = _validate({"parent": str(source), "body": request_case})
    assert result["valid"], result
    report = result["report"]
    assert report["dimensions"]["target_dim"] == 1 and report["dimensions"]["sequence_length"] == 2
    f = report["dimensions"]["feature_dim"]
    assert report["dimensions"]["lstm_trainable_parameters"] == 4 * 16 * (f + 16 + 2) + 17
    assert report["recipe_snapshot"]["nodes"][1]["parameters"] == training_parameters({})
    assert report["recipe_snapshot"]["metadata"]["cnn_temporal_execution"] == {"extraction_batch_size": 16, "evaluation_batch_size": 16}
    assert result["production_training_supported"] and not report["runtime_resource_admission_verified"]
    assert not report["source"]["encoder_data_independence_verified"]
    assert files(source) == before and torch.equal(rng, torch.get_rng_state()) and request_case == original
    swapped = copy.deepcopy(request_case)
    swapped["recipe_snapshot"]["nodes"].reverse()
    again = _validate({"parent": str(source), "body": swapped})
    assert again["report"]["recipe_identity"] == report["recipe_identity"]
    for change in ("lr", "dataset_version", "extraction", "evaluation"):
        changed = copy.deepcopy(request_case)
        if change == "lr":
            changed["recipe_snapshot"]["nodes"][1]["parameters"]["lr"] = .002
        elif change == "dataset_version":
            changed["artifact"]["version"] = "new-version"
        else:
            changed["recipe_snapshot"]["metadata"]["cnn_temporal_execution"] = {change + "_batch_size": 2}
        preview = _validate({"parent": str(source), "body": changed})
        assert preview["valid"] and preview["report"]["recipe_identity"] != report["recipe_identity"]
    graph = ModelGraph.from_dict(report["recipe_snapshot"])
    assert GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph)).shape.value == "cnn_temporal_v1"


@pytest.mark.parametrize("fault", ["pin", "source", "trainable", "coerced_bool", "extra_node", "edge", "edge_field", "output",
    "graph_field", "cnn_parameter", "lstm_parameter", "unknown_metadata", "execution", "no_data", "duplicate_id",
    "hidden", "lr", "epochs", "schema", "joint", "budget"])
def test_graph_rejects_ambiguous_or_unsupported_recipes(source, request_case, fault):
    graph = request_case["recipe_snapshot"]
    cnn, lstm = graph["nodes"]
    if fault == "pin":
        cnn["parameters"]["expected_source_identity"] = "0" * 64
    elif fault == "source":
        cnn["parameters"]["source_job_id"] = "other"
    elif fault == "trainable":
        cnn["trainable"] = True
    elif fault == "coerced_bool":
        lstm["trainable"] = "false"
    elif fault == "extra_node":
        graph["nodes"].append(copy.deepcopy(lstm))
    elif fault == "edge":
        graph["edges"][0]["source_port"] = "predictions"
    elif fault == "edge_field":
        graph["edges"][0]["ignored"] = True
    elif fault == "output":
        graph["output_node"] = "cnn"
    elif fault == "graph_field":
        graph["overrides"] = {}
    elif fault == "cnn_parameter":
        cnn["parameters"]["channels"] = [4]
    elif fault == "lstm_parameter":
        lstm["parameters"]["incremental"] = {}
    elif fault == "unknown_metadata":
        graph["metadata"]["hpo"] = {}
    elif fault == "execution":
        graph["metadata"]["cnn_temporal_execution"] = {"evaluation_batch_size": True}
    elif fault == "no_data":
        graph["metadata"] = {}
    elif fault == "duplicate_id":
        lstm["node_id"] = "cnn"
    elif fault == "hidden":
        lstm["parameters"]["hidden_dims"] = [True]
    elif fault == "lr":
        lstm["parameters"]["lr"] = float("nan")
    elif fault == "epochs":
        lstm["parameters"]["epochs"] = 257
    elif fault == "schema":
        graph["schema_version"] = "2.0"
    elif fault == "joint":
        graph["training_mode"] = "joint"
    else:
        lstm["parameters"]["hidden_dims"] = [512] * 4
    before = files(source)
    result = _validate({"parent": str(source), "body": request_case})
    assert not result["valid"] and result["report"] is None
    assert result["error_items"][0]["code"] == "CNN_TEMPORAL_GRAPH_INVALID"
    assert files(source) == before


def test_http_real_child_normalized_graph_and_openapi_without_new_job(trained_source, tmp_path):
    request = body(tmp_path)
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        source = client.post(f"/jobs/{trained_source.name}/cnn-temporal-source/validate", json=request).json()
        assert source["valid"], source
        payload = {"artifact": request["artifact"], "recipe_snapshot": recipe(trained_source.name,
            source["report"]["source"]["source_identity"], request["parameters"])}
        before = client.get("/jobs").json()
        endpoint = f"/jobs/{trained_source.name}/cnn-temporal-graph/validate"
        response = client.post(endpoint, json=payload)
        assert response.status_code == 200 and response.json()["valid"], response.text
        assert response.json()["production_training_supported"]
        assert client.get("/jobs").json() == before
        assert client.post(endpoint, json={**payload, "parameters": {}}).status_code == 422
        assert client.post("/jobs/missing/cnn-temporal-graph/validate", json=payload).status_code == 404
        cap = client.get("/capabilities/cnn-temporal").json()["graph_contract"]
        assert cap == graph_contract()
        properties = cap["nodes"]["LSTMBlackbox"]["parameters_schema"]["properties"]
        assert all(value["description_zh"] for value in properties.values())
        assert client.get("/openapi.json").json()["components"]["schemas"]["CnnTemporalGraphValidationRequest"]["additionalProperties"] is False


def test_pure_training_contract_matches_defaults_when_torch_is_unavailable():
    result = subprocess.run([sys.executable, "-B", "-c",
        "import sys; sys.modules['torch'] = None; "
        "from dsnnml.domain.cnn_temporal_graph import graph_contract; "
        "assert graph_contract(); assert sys.modules['torch'] is None"], capture_output=True, text=True, timeout=15)
    assert result.returncode == 0, result.stderr
    schema = training_parameters_schema()
    assert training_parameters({}) == {name: value["default"] for name, value in schema["properties"].items() if "default" in value}
    assert "component_definition" not in training_parameters({})
    value = training_parameters({})
    value["hidden_dims"].append(20)
    assert training_parameters({})["hidden_dims"] == [16]


def test_model_graph_roundtrip_is_accepted_and_owned():
    from scripts.generate_cnn_temporal_sample import sample_parameters
    raw = recipe("source", "a" * 64, sample_parameters())
    canonical = validate_cnn_temporal_graph(raw, source_job_id="source")
    roundtrip = ModelGraph.from_dict(canonical).to_dict()
    assert validate_cnn_temporal_graph(roundtrip, source_job_id="source") == canonical
    assert json.loads(json.dumps(raw)) == raw and raw["nodes"][1]["parameters"] == {}


def test_repository_template_with_explicit_real_source(source):
    root = Path(__file__).resolve().parents[2]
    request = json.loads((root / "examples/cnn_temporal_preflight/graph_validation_request.json").read_text(encoding="utf-8"))
    graph = request["recipe_snapshot"]
    parameters = graph["metadata"]["cnn_temporal_data"]
    # Materialized URI is machine-specific; derive the local repository sample.
    request["artifact"]["uri"] = (root / "examples/cnn_temporal_preflight/grid_sequence.npz").as_uri()
    first = _validate({"parent": str(source), "body": {"artifact": request["artifact"], "parameters": parameters}})
    assert first["valid"], first
    graph["nodes"][0]["parameters"].update(source_job_id=source.name,
        expected_source_identity=first["report"]["source"]["source_identity"])
    preview = _validate({"parent": str(source), "body": request})
    assert preview["valid"] and preview["report"]["data"]["window_counts"] == {"train": 6, "validation": 3, "test": 3}
