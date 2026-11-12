"""CNN supervised grid production through public handlers and isolated workers."""

from __future__ import annotations

import time
from pathlib import Path

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient

from dsnnml.inference import InferenceEngine
from dsnnml.service.app import create_app


def _recipe() -> dict:
    return {
        "graph_id": "cnn-grid-regression-v1",
        "name": "Synthetic supervised grid regression",
        "nodes": [
            {
                "node_id": "cnn",
                "component": "CNNFieldEncoder",
                "kind": "neural_network",
                "trainable": True,
                "input_ports": ["training_data"],
                "output_ports": ["predictions"],
                "parameters": {
                    "input_variables": ["pressure_grid", "temperature_grid"],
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
            }
        ],
        "edges": [],
        "output_node": "cnn",
        "training_mode": "staged",
    }


def _dataset(path: Path) -> dict[str, np.ndarray]:
    rng = np.random.default_rng(118)
    arrays = {}
    for split, count in (("train", 10), ("validation", 4), ("test", 4)):
        # Distinct channel scales and a non-square grid expose normalization
        # axis and flatten-order mistakes. Last train minibatch has one sample.
        grids = rng.normal(size=(count, 2, 4, 5)).astype(np.float32)
        grids += rng.uniform(-1, 1, size=(count, 2, 1, 1)).astype(np.float32)
        grids = grids * np.array([2, 10], dtype=np.float32)[None, :, None, None]
        grids += np.array([100, 300], dtype=np.float32)[None, :, None, None]
        arrays[split + "_grids"] = grids
        arrays[split + "_targets"] = grids.mean(axis=(2, 3))
    np.savez_compressed(path, **arrays)
    return arrays


def _request(path: Path) -> dict:
    return {
        "name": "CNN API integration",
        "recipe_snapshot": _recipe(),
        "data_bindings": {
            "cnn.training_data": {
                "artifact_id": "cnn-api-dataset-v1",
                "uri": path.as_uri(),
                "format": "npz",
                "kind": "dataset",
                "version": "synthetic-1",
                "metadata": {
                    "contract_id": "grid-supervised-v1",
                    "dataset_version": "synthetic-1",
                    "variable_units": {"pressure_mean": "Pa", "temperature_mean": "K"},
                },
            }
        },
        "requested_delivery_format": "onnx",
        "device": "cpu",
    }


def _wait(client, job_id: str, timeout: float = 90) -> dict:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        response = client.get(f"/jobs/{job_id}")
        assert response.status_code == 200, response.text
        info = response.json()
        if info["status"] in {"succeeded", "failed", "canceled"}:
            return info
        time.sleep(0.05)
    raise TimeoutError(job_id)


def test_cnn_api_exports_physical_predictions_and_scoped_acceptance(tmp_path):
    path = tmp_path / "grids.npz"
    arrays = _dataset(path)
    request = _request(path)
    # Loose synthetic thresholds check plumbing, not engineering accuracy.
    request["acceptance_criteria"] = [
        {
            "criterion_id": "overall_r2",
            "metric": "r2",
            "operator": "gte",
            "threshold": -1e6,
            "scope": "end_to_end",
            "unit": "1",
            "required": True,
        }
    ] + [
        {
            "criterion_id": variable + "_rmse",
            "metric": "rmse",
            "operator": "lte",
            "threshold": 1e6,
            "scope": "output." + variable,
            "unit": unit,
            "required": True,
        }
        for variable, unit in (("pressure_mean", "Pa"), ("temperature_mean", "K"))
    ]
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post(
            "/datasets/validate",
            json={
                "contract_id": "grid-supervised-v1",
                "artifact": request["data_bindings"]["cnn.training_data"],
                "parameters": request["recipe_snapshot"]["nodes"][0]["parameters"],
            },
        )
        assert response.status_code == 200, response.text
        assert response.json()["valid"] is True
        response = client.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        reference = response.json()
        assert reference["delivery_capability"]["delivery_type"] == "grid_regression_model"
        job_id = reference["job_id"]
        info = _wait(client, job_id)
        assert info["status"] == "succeeded", info.get("error")
        assert info["summary"]["execution_shape"] == "grid_regression"
        assert info["summary"]["component"] == "CNNFieldEncoder"
        assert info["acceptance_status"] == "passed"
        stages = client.get(f"/jobs/{job_id}/stages").json()
        assert len(stages) == 1
        assert stages[0]["execution_runtime"]["executor"] == "node_process"
        assert stages[0]["output_artifacts"]["predictions"]["format"] == "onnx"
        card_response = client.get(f"/jobs/{job_id}/card")
        assert card_response.status_code == 200, card_response.text
        card = card_response.json()
        assert card["architecture"] == "CNNFieldEncoder"
        assert card["model_contract"]["execution_shape"] == "grid_regression"
        assert card["evaluation"]["sample_count"] == 4
        assert card["training"]["split_sizes"] == {"train": 10, "validation": 4, "test": 4}
        assert card["training"]["resume_supported"] is True
        assert card["training"]["resume_granularity"] == "completed_epoch"
        normalization = card["normalization"]
        assert normalization["source"] == "train_grids_and_train_targets_only"
        assert card["evaluation"]["source"] == "test_grids_only"
        np.testing.assert_allclose(
            normalization["input_mean"],
            arrays["train_grids"].mean(axis=(0, 2, 3)),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            normalization["output_mean"],
            arrays["train_targets"].mean(axis=0),
            rtol=1e-5,
            atol=1e-5,
        )
        assert card["acceptance"] == info["acceptance"]
        model_response = client.get(f"/jobs/{job_id}/model")
        assert model_response.status_code == 200
        assert model_response.headers["content-type"] == "application/octet-stream"
        assert "_cnn_regressor.onnx" in model_response.headers["content-disposition"]
        model = onnx.load_from_string(model_response.content)
        onnx.checker.check_model(model)
        assert len(model.graph.input) == len(model.graph.output) == 1
        assert model.graph.input[0].type.tensor_type.shape.dim[-1].dim_value == 40
        assert model.graph.output[0].type.tensor_type.shape.dim[-1].dim_value == 2
        downloaded = tmp_path / "downloaded.onnx"
        downloaded.write_bytes(model_response.content)
        assert client.get(f"/jobs/{job_id}/bundle").status_code == 404

    engine = InferenceEngine()
    registered = engine.register_model("cnn", str(downloaded))
    assert registered.kind == "stateless"
    assert (registered.input_dim, registered.output_dim) == (40, 2)
    flat = arrays["test_grids"].reshape(4, 40)
    predictions, _ = engine.predict("cnn", flat)
    assert predictions.shape == (4, 2)
    assert np.isfinite(predictions).all()
    single, _ = engine.predict("cnn", flat[0])
    np.testing.assert_allclose(single[0], predictions[0], rtol=1e-5, atol=1e-5)
    for index, variable in enumerate(("pressure_mean", "temperature_mean")):
        measured = float(
            np.sqrt(
                np.mean(
                    (predictions[:, index] - arrays["test_targets"][:, index]) ** 2,
                )
            )
        )
        assert card["evaluation"]["per_variable"][variable]["rmse"] == pytest.approx(
            measured,
            rel=1e-5,
            abs=1e-5,
        )
        criterion = info["acceptance"]["criteria"][index + 1]
        assert criterion["actual"] == pytest.approx(measured, rel=1e-5, abs=1e-5)
        assert criterion["sample_count"] == 4
        assert criterion["dataset_version"] == "synthetic-1"


def test_cnn_capabilities_describe_required_grid_binding_and_no_fmu(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        catalog = client.get("/capabilities/components").json()["components"]
        component = next(item for item in catalog if item["component"] == "CNNFieldEncoder")
        assert component["status"] == "production"
        assert component["node_contracts_complete"] is True
        assert component["export_formats"] == ["onnx"]
        assert component["planned_formats"] == component["readiness_checks"] == []
        assert set(component["parameter_schema"]["required"]) == {
            "input_variables",
            "output_variables",
        }
        assert component["parameter_schema"]["allOf"]  # Conditional L / H,W / D,H,W requirements.
        result = client.post("/model-graphs/validate", json={"graph": _recipe()})
        assert result.status_code == 200, result.text
        profile = result.json()
        assert profile["production_ready"] is True
        assert profile["execution_shape"] == "grid_regression"
        assert profile["delivery_capability"]["readiness_checks"] == []
        devices = client.get("/capabilities/devices").json()
        assert "grid_regression" in devices["gpu_accelerated_execution_shapes"]
        assert "CNNFieldEncoder" in devices["gpu_accelerated_components"]


@pytest.mark.parametrize("delivery_format", ["fmu", "bundle"])
def test_cnn_unsupported_delivery_creates_no_job(tmp_path, delivery_format, monkeypatch):
    monkeypatch.setattr("dsnnml.fmu.packaging.available", lambda: False)
    request = _request(tmp_path / "not-read.npz")
    request["requested_delivery_format"] = delivery_format
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "DELIVERY_FORMAT_UNSUPPORTED"
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("overrides", [{"epochs": 3}, {"export_onnx": False}])
def test_cnn_temporary_training_overrides_create_no_job(tmp_path, overrides):
    request = _request(tmp_path / "not-read.npz")
    request["overrides"] = overrides
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
        assert client.get("/jobs").json()["jobs"] == []


def test_cnn_dataset_mismatch_fails_isolated_job_without_delivering_model(tmp_path):
    path = tmp_path / "wrong-grid.npz"
    _dataset(path)
    request = _request(path)
    request["recipe_snapshot"]["nodes"][0]["parameters"]["grid_width"] = 6
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        info = _wait(client, job_id)
        assert info["status"] == "failed"
        assert client.get(f"/jobs/{job_id}/model").status_code == 409
