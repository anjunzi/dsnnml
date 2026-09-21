"""Public handled errors have one shape, including framework failures."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app


@pytest.mark.parametrize("method,path,payload,status,code", [
    ("get", "/not-a-route", None, 404, "HTTP_404"),
    ("post", "/jobs", {}, 405, "HTTP_405"),
    ("get", "/jobs/not-a-job", None, 404, "JOB_NOT_FOUND"),
    ("post", "/production-orders", {}, 422, "REQUEST_VALIDATION_FAILED"),
    ("post", "/model-graphs/validate", {}, 422, "REQUEST_VALIDATION_FAILED"),
    ("post", "/datasets/validate", {}, 422, "REQUEST_VALIDATION_FAILED"),
    ("post", "/coupling/conservation", {}, 422, "REQUEST_VALIDATION_FAILED"),
])
def test_http_error_envelope_is_structured_only(tmp_path, method, path, payload, status, code):
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        response = client.request(method, path, json=payload)
        assert response.status_code == status
        assert set(response.json()) == {"error"}
        assert response.json()["error"]["code"] == code
        if status == 405:
            assert "GET" in response.headers["allow"]


def test_validation_diagnostics_do_not_echo_request_data(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        response = client.post("/production-orders", json={
            "name": "bad", "recipe_snapshot": "private-secret-marker",
        })
        assert response.status_code == 422
        assert "private-secret-marker" not in response.text
        error = response.json()["error"]
        assert error["location"]["field"] == "recipe_snapshot"
        assert error["details"]["errors"]


def test_graph_errors_have_no_duplicate_text_lists(tmp_path):
    graph = {"graph_id": "demo", "name": "POD", "nodes": [
        {"node_id": "pod", "component": "PODReducer", "kind": "reduction"},
    ], "output_node": "pod"}
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        for candidate in ({**graph, "output_node": "missing"}, graph):
            response = client.post("/model-graphs/validate", json={"graph": candidate})
            assert response.status_code == 200
            result = response.json()
            assert not {"errors", "readiness_errors"} & result.keys()
            assert result["error_items"] or result["readiness_error_items"]


def test_openapi_uses_same_error_contract_for_all_validation_responses(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        schema = client.get("/openapi.json").json()
        models = schema["components"]["schemas"]
        assert set(models["ApiErrorResponse"]["properties"]) == {"error"}
        assert "HTTPValidationError" not in models
        assert not {"errors", "readiness_errors"} & models["ModelGraphValidationResult"]["properties"].keys()
        for item in schema["paths"].values():
            for operation in item.values():
                if "responses" in operation and "422" in operation["responses"]:
                    ref = operation["responses"]["422"]["content"]["application/json"]["schema"]
                    assert ref == {"$ref": "#/components/schemas/ApiErrorResponse"}
