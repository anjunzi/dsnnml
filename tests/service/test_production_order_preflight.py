"""Unified production preflight is complete, structured and side-effect free."""

from __future__ import annotations

import numpy as np
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app


def _request(path):
    return {
        "order_id": "preflight-cnn-v1",
        "name": "CNN production preflight",
        "recipe_snapshot": {
            "graph_id": "preflight-cnn-v1",
            "name": "CNN production preflight",
            "nodes": [{
                "node_id": "cnn",
                "component": "CNNFieldEncoder",
                "kind": "neural_network",
                "trainable": True,
                "input_ports": ["training_data"],
                "output_ports": ["predictions"],
                "parameters": {
                    "input_variables": ["pressure", "temperature"],
                    "output_variables": ["pressure_mean", "temperature_mean"],
                    "grid_height": 4,
                    "grid_width": 5,
                    "channels": [4, 8],
                    "kernel_size": 3,
                    "epochs": 2,
                    "batch_size": 3,
                    "lr": 0.001,
                    "seed": 42,
                },
            }],
            "edges": [],
            "output_node": "cnn",
            "training_mode": "staged",
        },
        "data_bindings": {
            "cnn.training_data": {
                "artifact_id": "preflight-cnn-data-v1",
                "uri": path.as_uri(),
                "kind": "dataset",
                "format": "npz",
                "version": "v1",
                "metadata": {
                    "contract_id": "grid-supervised-v1",
                    "dataset_version": "v1",
                },
            }
        },
        "device": "cpu",
        "requested_delivery_format": "onnx",
    }


def _write_dataset(path, *, wrong_grid=False):
    rng = np.random.default_rng(20261024)
    shape = (3, 6) if wrong_grid else (4, 5)
    arrays = {}
    for split, count in (("train", 8), ("validation", 4), ("test", 4)):
        grids = rng.normal(size=(count, 2, *shape)).astype(np.float32)
        arrays[split + "_grids"] = grids
        arrays[split + "_targets"] = grids.mean(axis=(2, 3))
    np.savez_compressed(path, **arrays)


def test_valid_preflight_reads_data_but_creates_no_order_or_run(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    dataset = tmp_path / "cnn.npz"
    _write_dataset(dataset)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders/validate", json=_request(dataset))
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["valid"] is True
        assert report["submission_ready"] is True
        assert report["side_effects"] is False
        assert report["validator_version"].startswith("dsnnml-")
        assert report["request_sha256"].startswith("sha256:")
        assert len(report["request_sha256"]) == 71
        assert report["order_id"] == "preflight-cnn-v1"
        assert report["resolved_device"] == "cpu"
        assert report["execution_shape"] == "grid_regression"
        assert report["dataset_validations"][0]["binding_name"] == "cnn.training_data"
        assert report["dataset_validations"][0]["valid"] is True
        assert {item["status"] for item in report["checks"]} <= {"passed", "warning"}
        assert client.get("/production-orders").json()["orders"] == []
        assert client.get("/jobs").json()["jobs"] == []


def test_preflight_blocks_dataset_shape_mismatch_without_creating_state(tmp_path, monkeypatch):
    monkeypatch.setattr("tempfile.tempdir", str(tmp_path))
    dataset = tmp_path / "wrong-grid.npz"
    _write_dataset(dataset, wrong_grid=True)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders/validate", json=_request(dataset))
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["valid"] is False
        assert report["submission_ready"] is False
        assert next(item for item in report["checks"] if item["name"] == "datasets")["status"] == "failed"
        assert report["error_items"]
        assert client.get("/production-orders").json()["orders"] == []
        assert client.get("/jobs").json()["jobs"] == []


def test_preflight_requires_contract_coverage_before_marking_submission_ready(tmp_path):
    dataset = tmp_path / "cnn.npz"
    _write_dataset(dataset)
    request = _request(dataset)
    request["data_bindings"]["cnn.training_data"]["metadata"].pop("contract_id")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders/validate", json=request)
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["valid"] is True
        assert report["submission_ready"] is False
        assert report["dataset_validations"] == []
        assert report["warning_items"][0]["code"] == "DATASET_PREFLIGHT_NOT_APPLICABLE"
        datasets = next(item for item in report["checks"] if item["name"] == "datasets")
        assert datasets["status"] == "warning"
        assert datasets["details"]["unverified_count"] == 1
        assert client.get("/production-orders").json()["orders"] == []
        assert client.get("/jobs").json()["jobs"] == []


def test_preflight_contract_is_documented_in_openapi(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        spec = client.get("/openapi.json").json()
    operation = spec["paths"]["/production-orders/validate"]["post"]
    request_schema = operation["requestBody"]["content"]["application/json"]["schema"]
    response_schema = operation["responses"]["200"]["content"]["application/json"]["schema"]
    assert request_schema["$ref"].endswith("/ProductionOrderSubmit")
    assert response_schema["$ref"].endswith("/ProductionOrderPreflightResult")
    fields = spec["components"]["schemas"]["ProductionOrderPreflightResult"]["properties"]
    assert all(fields[name].get("description") for name in fields)

