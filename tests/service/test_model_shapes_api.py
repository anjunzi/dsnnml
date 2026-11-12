"""Read-only HTTP Shape reporting; no data access, allocation or job dispatch."""

import copy

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_model_shapes import parameters


def test_shape_api_does_not_allocate_model_probe_device_or_create_run(tmp_path, monkeypatch):
    import torch

    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("shape explanation attempted runtime work")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "resolve", forbidden)
        monkeypatch.setattr("dsnnml.service.dataset_validation.validate_dataset_artifact", forbidden)
        before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        body = {"component": "CNNFieldEncoder", "parameters": parameters(3),
                "task_dimensions": {"batch": "B", "spatial_shape": [3, 4, 5]}}
        original = copy.deepcopy(body)
        response = client.post("/model-architectures/infer-shapes", json=body)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["valid"] and report["input_shapes"]["input"] == ["B", 2, 3, 4, 5]
        assert not report["dispatch_authorized"] and not report["side_effects"]
        assert body == original
        assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []


@pytest.mark.parametrize("dimensions", [{"batch": True}, {"batch": "2"}, {"unknown": 1}])
def test_request_schema_is_strict(tmp_path, dimensions):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/model-architectures/infer-shapes", json={
            "component": "CNNFieldEncoder", "parameters": parameters(), "task_dimensions": dimensions})
        assert response.status_code == 422


def test_shape_errors_and_openapi_are_explicit(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/model-architectures/infer-shapes", json={"component": "Transformer", "parameters": {}})
        assert response.status_code == 200 and response.json()["valid"] is False
        assert response.json()["shape_status"] == "unresolved"
        assert response.json()["error_items"][0]["code"] == "SHAPE_COMPONENT_UNSUPPORTED"
        assert response.json()["error_items"][0]["location"]["field"] == "component"
        spec = client.get("/openapi.json").json()
        for name in ("ModelShapeRequest", "ModelShapeResult", "ShapeLayer", "ShapeDimensions"):
            assert all(field.get("description") for field in spec["components"]["schemas"][name]["properties"].values())
        operation = spec["paths"]["/model-graphs/infer-shapes"]["post"]
        assert operation["requestBody"]["content"]["application/json"]["schema"]["$ref"].endswith("/GraphShapeRequest")
        assert operation["responses"]["200"]["content"]["application/json"]["schema"]["$ref"].endswith("/GraphShapeResult")
        # Registration is not arbitrary-DAG support or an empty successful report.
        graph_request = {"graph": {
            "schema_version": "1.0", "graph_id": "unsupported-shape", "name": "单CNN图",
            "nodes": [{"node_id": "cnn", "component": "CNNFieldEncoder", "kind": "neural_network",
                       "trainable": True, "parameters": dict(parameters(), grid_height=4, grid_width=5),
                       "input_ports": ["training_data"], "output_ports": ["predictions"]}],
            "edges": [], "output_node": "cnn", "training_mode": "staged"}}
        response = client.post("/model-graphs/infer-shapes", json=graph_request)
        assert response.status_code == 200
        report = response.json()
        assert not report["valid"] and report["shape_status"] == "unresolved"
        assert report["error_items"][0]["code"] == "SHAPE_GRAPH_UNSUPPORTED", report
        assert not report["dispatch_authorized"] and not report["nodes"]
        graph_request["graph"]["nodes"][0]["input_ports"] = ["input"]
        invalid = client.post("/model-graphs/infer-shapes", json=graph_request).json()
        assert not invalid["valid"] and invalid["error_items"][0]["code"] == "SHAPE_GRAPH_INVALID"
