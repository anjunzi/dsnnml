"""A saved LSTM definition keeps its identity inside the fixed CNN graph."""

import copy

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.lstm_architecture import validate_lstm_definition
from dsnnml.service.app import create_app
from tests.domain.test_cnn_temporal_shapes import request
from tests.domain.test_lstm_architecture import draft


def custom_request():
    body = request()
    definition = draft()
    definition["architecture"].update(hidden_dims=[4, 3], dropout=.2)
    pinned = validate_lstm_definition(definition, require_digest=False)
    body["graph"]["nodes"][1]["parameters"] = {"component_definition": pinned, "epochs": 2}
    return body


def test_saved_lstm_definition_shape_identity_and_last_step_output(tmp_path):
    body = custom_request()
    original = copy.deepcopy(body)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        response = client.post("/model-graphs/infer-shapes", json=body)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["valid"], report
        assert report["execution_shape"] == "cnn_temporal_v1"
        assert report["output_shapes"] == {"next_targets": [3, 2]}
        # Two LSTMs: 192 + 108; final 3->2 Linear: 8.
        assert report["parameter_counts"]["trainable"] == 308
        assert report["nodes"][1]["call"]["definition_sha256"] == (
            body["graph"]["nodes"][1]["parameters"]["component_definition"]["definition_sha256"])
        assert not report["dispatch_authorized"] and not report["source_bindings"]["cnn"]["weights_verified"]
        assert client.get("/jobs").json()["jobs"] == client.get("/production-orders").json()["orders"] == []
        assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert body == original


def test_capability_limits_match_fixed_composition_not_standalone_lstm(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.get("/capabilities/cnn-temporal")
        assert response.status_code == 200, response.text
        schema = response.json()["graph_contract"]["nodes"]["LSTMBlackbox"]["parameters_schema"]
        definition = schema["properties"]["component_definition"]
        widths = definition["properties"]["architecture"]["properties"]["hidden_dims"]
        assert widths["maxItems"] == 4 and widths["items"]["maximum"] == 512
        assert definition["description_zh"] and "default" not in definition
        assert {tuple(item["not"]["required"]) for item in schema["allOf"]} == {
            ("component_definition", "hidden_dims"), ("component_definition", "dropout")}


@pytest.mark.parametrize("fault", ["digest", "hidden_dims", "dropout", "layers", "width", "bool_width", "missing_digest", "kind"])
def test_invalid_or_conflicting_saved_component_cannot_obtain_graph_permission(tmp_path, fault):
    body = custom_request()
    parameters = body["graph"]["nodes"][1]["parameters"]
    definition = parameters["component_definition"]
    if fault == "digest":
        definition["definition_sha256"] = "0" * 64
    elif fault in {"hidden_dims", "dropout"}:
        parameters[fault] = [4, 3] if fault == "hidden_dims" else .2
    elif fault in {"layers", "width"}:
        definition["architecture"]["hidden_dims"] = [4] * 5 if fault == "layers" else [513]
        definition.pop("definition_sha256")
        parameters["component_definition"] = validate_lstm_definition(definition, require_digest=False)
    elif fault == "bool_width":
        definition["architecture"]["hidden_dims"] = [True]
    elif fault == "missing_digest":
        definition.pop("definition_sha256")
    else:
        definition["base_component"] = "CNNFieldEncoder"
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/model-graphs/infer-shapes", json=body)
        assert response.status_code == 200, response.text
        report = response.json()
        assert not report["valid"] and report["error_items"] and not report["dispatch_authorized"]
        assert client.get("/jobs").json()["jobs"] == client.get("/production-orders").json()["orders"] == []
