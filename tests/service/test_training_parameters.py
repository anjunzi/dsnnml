import json

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.schemas import (
    IncrementalCandidateSubmit,
    JobRetryRequest,
    ProductionOrderSubmit,
    RetrainRequest,
    SACCandidateSubmit,
    SACCandidateValidationRequest,
)
from dsnnml.service.training_parameters import training_parameter_catalog


@pytest.mark.parametrize("operation,model", [
    ("new_training", ProductionOrderSubmit), ("retry", JobRetryRequest), ("fine_tune", IncrementalCandidateSubmit),
    ("retrain", RetrainRequest),
])
def test_request_schema_is_authoritative_and_refs_are_self_contained(operation, model):
    catalog = training_parameter_catalog()
    schema = catalog.request_schemas[operation]
    assert schema == model.model_json_schema()
    mode = next(m for m in catalog.training_capabilities.modes if m.operation == operation)
    assert set(mode.editable_fields) == set(schema["properties"])

    def walk(value):
        if isinstance(value, dict):
            if "$ref" in value:
                assert value["$ref"].startswith("#/$defs/")
                assert value["$ref"].split("/")[-1] in schema["$defs"]
            for item in value.values():
                walk(item)
        elif isinstance(value, list):
            for item in value:
                walk(item)

    walk(schema)


def test_defaults_and_bounds_are_not_recommended_or_extended():
    catalog = training_parameter_catalog()
    properties = catalog.request_schemas["fine_tune"]["properties"]
    assert properties["epochs"]["default"] == 2
    assert properties["epochs"]["minimum"] == 1
    assert properties["epochs"]["maximum"] == 256
    assert properties["lr"]["exclusiveMinimum"] == 0
    assert properties["lr"]["maximum"] == 1
    assert "新增" in properties["artifact"]["description"]
    assert "channels" not in properties
    assert "artifact" not in catalog.request_schemas["retry"]["properties"]
    assert catalog.request_schemas["retrain"]["properties"]["initialization_policy"]["const"] == "fresh"
    assert "recommended" not in json.dumps(catalog.request_schemas)


def test_no_mutable_schema_cache():
    first = training_parameter_catalog()
    first.request_schemas["fine_tune"]["properties"]["epochs"]["default"] = -1
    first.component_catalog.components[0].parameter_schema.clear()
    second = training_parameter_catalog()
    assert second.request_schemas["fine_tune"]["properties"]["epochs"]["default"] == 2
    assert second.component_catalog.components[0].parameter_schema


def test_http_catalog_matches_existing_endpoints_and_creates_no_jobs(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        before = client.get("/jobs").json()
        response = client.get("/capabilities/training-parameters")
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["schema_version"] == "1.0"
        assert result["validation_scope"] == "declarative_only"
        assert result["training_capabilities"] == client.get("/capabilities/training-modes").json()
        assert result["component_catalog"] == client.get("/capabilities/components").json()
        assert result["training_capabilities"]["parent_eligibility"] == "not_evaluated"
        assert result["validation_notes_zh"]
        assert client.get("/jobs").json() == before
        assert len(json.dumps(result).encode()) < 1024 * 1024
        schemas = client.get("/openapi.json").json()["components"]["schemas"]
        assert "TrainingParameterCatalog" in schemas
        assert all(field.get("description") for field in schemas["TrainingParameterCatalog"]["properties"].values())
        assert "SACCandidateSubmit" in " ".join(result["validation_notes_zh"])
        for suffix, model in (("", SACCandidateSubmit), ("/validate", SACCandidateValidationRequest)):
            operation = client.get("/openapi.json").json()["paths"]["/jobs/{job_id}/sac-candidates" + suffix]["post"]
            request_schema = operation["requestBody"]["content"]["application/json"]["schema"]
            assert request_schema["$ref"] == "#/components/schemas/" + model.__name__
            assert set(schemas[model.__name__]["properties"]) == set(model.model_fields)
        assert "checkpoint_interval_steps" in schemas["SACCandidateParameters"]["properties"]
