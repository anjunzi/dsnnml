"""Definition and arithmetic planning only; no training or model construction."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_lstm_architecture import draft


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as value:
        yield value


def test_catalog_validation_and_planning_do_not_create_jobs(client, monkeypatch):
    import dsnnml.models.lstm_blackbox as models

    def forbidden(*args, **kwargs):
        raise AssertionError("design API must not construct a model")

    monkeypatch.setattr(models.LSTMBlackbox, "__init__", forbidden)
    before = client.get("/jobs").json()
    catalog = client.get("/capabilities/component-designs")
    assert catalog.status_code == 200
    items = {x["base_component"]: x for x in catalog.json()["definitions"]}
    assert items["CNNFieldEncoder"]["production_training_supported"] is True
    lstm = items["LSTMBlackbox"]
    assert lstm["production_training_supported"] is True
    assert lstm["execution_parameter"].endswith("component_definition")
    assert lstm["execution_shapes"] == ["blackbox", "same_grid_temporal_v1", "cnn_temporal_v1"]
    response = client.post("/component-definitions/validate", json={"definition": draft()})
    assert response.status_code == 200 and response.json()["valid"]
    assert response.json()["persisted"] is False
    pinned = response.json()["definition"]
    response = client.post("/component-definitions/lstm/plan", json={
        "definition": pinned, "input_dim": 3, "output_dim": 2})
    assert response.status_code == 200 and response.json()["valid"]
    result = response.json()
    assert result["plan"]["parameter_count"] == 650
    assert not result["persisted"] and result["production_training_supported"]
    assert client.get("/jobs").json() == before


@pytest.mark.parametrize("component", ["unknown", None, [], 42])
def test_unknown_base_is_structured_error(client, component):
    raw = draft()
    raw["base_component"] = component
    response = client.post("/component-definitions/validate", json={"definition": raw})
    assert response.status_code == 200
    assert response.json()["valid"] is False
    assert response.json()["error_items"][0]["code"] == "COMPONENT_DEFINITION_INVALID"


@pytest.mark.parametrize("dimension", [True, "3", 3.5, 0, 4097])
def test_request_dimensions_are_strict(client, dimension):
    response = client.post("/component-definitions/lstm/plan", json={
        "definition": draft(), "input_dim": dimension, "output_dim": 2})
    assert response.status_code == 422


def test_missing_digest_and_oversized_structure_fail_closed(client):
    raw = draft()
    response = client.post("/component-definitions/lstm/plan", json={
        "definition": raw, "input_dim": 3, "output_dim": 2})
    assert not response.json()["valid"] and response.json()["plan"] is None
    raw["architecture"]["hidden_dims"] = [1024] * 8
    pinned = client.post("/component-definitions/validate", json={"definition": raw}).json()["definition"]
    response = client.post("/component-definitions/lstm/plan", json={
        "definition": pinned, "input_dim": 3, "output_dim": 2})
    assert not response.json()["valid"] and response.json()["plan"] is None
    assert client.get("/jobs").json()["jobs"] == []


def test_openapi_explains_readonly_boundaries(client):
    response = client.get("/openapi.json")
    assert response.status_code == 200
    schemas = response.json()["components"]["schemas"]
    for name in ("LstmArchitecturePlanRequest", "LstmArchitecturePlanResult"):
        assert all(field.get("description") for field in schemas[name]["properties"].values())
    assert schemas["LstmArchitecturePlanRequest"]["additionalProperties"] is False
