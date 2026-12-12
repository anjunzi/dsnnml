"""Public anomaly-production contract through a real isolated node worker."""

from __future__ import annotations

import time
import typing as _typing
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import onnx
import pytest
from fastapi.testclient import TestClient

from dsnnml.inference import InferenceEngine
from dsnnml.service.app import create_app
from dsnnml.service.compute_device import ComputeDeviceRuntime


def _recipe() -> dict:
    return {
        "graph_id": "transformer-anomaly-v1",
        "name": "Transformer window anomaly detector",
        "nodes": [
            {
                "node_id": "detector",
                "component": "TransformerAnomalyDetector",
                "kind": "neural_network",
                "trainable": True,
                "input_ports": ["training_data"],
                "output_ports": ["anomaly_scores"],
                "parameters": {
                    "seq_len": 8,
                    "sensor_variables": ["sensor_1", "sensor_2", "sensor_3"],
                    "d_model": 8,
                    "n_heads": 2,
                    "n_layers": 1,
                    "ffn_dim": 16,
                    "dropout": 0.0,
                    "epochs": 2,
                    "batch_size": 8,
                    "lr": 0.001,
                    "threshold_quantile": 0.95,
                    "seed": 42,
                },
            }
        ],
        "edges": [],
        "output_node": "detector",
    }


def _dataset(path: Path) -> _typing.Dict[str, np.ndarray]:
    rng = np.random.default_rng(57)
    physical_mean = np.asarray([10.0, 300.0, -7.0], dtype=np.float32)
    physical_scale = np.asarray([2.0, 10.0, 0.25], dtype=np.float32)

    def normal(count: int) -> np.ndarray:
        return physical_mean + rng.normal(size=(count, 8, 3)).astype(np.float32) * physical_scale

    test = normal(12)
    test[6:] += 12.0 * physical_scale
    arrays = {
        "train_windows": normal(16),
        "calibration_windows": normal(12),
        "test_windows": test,
        "test_labels": np.asarray([0] * 6 + [1] * 6, dtype=np.int64),
    }
    np.savez_compressed(path, **arrays)
    return arrays


def _request(path: Path) -> dict:
    return {
        "name": "Anomaly API integration",
        "recipe_snapshot": _recipe(),
        "data_bindings": {
            "detector.training_data": {
                "artifact_id": "anomaly-api-dataset-v1",
                "uri": path.as_uri(),
                "format": "npz",
                "kind": "dataset",
                "metadata": {"contract_id": "window-anomaly-v1"},
            },
        },
        "requested_delivery_format": "onnx",
        "device": "cpu",
    }


def _wait(client: TestClient, job_id: str) -> dict:
    deadline = time.monotonic() + 90
    while time.monotonic() < deadline:
        response = client.get(f"/jobs/{job_id}")
        assert response.status_code == 200, response.text
        info = response.json()
        if info["status"] in {"succeeded", "failed", "canceled"}:
            return info
        time.sleep(0.05)
    raise TimeoutError(f"anomaly job did not finish: {job_id}")


def _classification_metrics(labels: np.ndarray, predictions: np.ndarray) -> dict:
    scores, flags = predictions[:, 0], predictions[:, 1].astype(bool)
    positive = labels == 1
    tp = int(np.sum(flags & positive))
    fp = int(np.sum(flags & ~positive))
    fn = int(np.sum(~flags & positive))
    positives = scores[positive, None]
    negatives = scores[None, ~positive]
    return {
        "roc_auc": float(np.mean((positives > negatives) + 0.5 * (positives == negatives))),
        "precision": tp / (tp + fp) if tp + fp else 0.0,
        "recall": tp / (tp + fn) if tp + fn else 0.0,
        "f1": 2 * tp / (2 * tp + fp + fn) if 2 * tp + fp + fn else 0.0,
        "false_positive_rate": fp / int(np.sum(~positive)),
    }


def test_anomaly_production_api_exports_predictions_matching_holdout_metrics(tmp_path):
    path = tmp_path / "anomaly.npz"
    arrays = _dataset(path)
    request = _request(path)
    # These thresholds verify contract wiring on synthetic data, not engineering
    # acceptance. In particular, FPR <= 1 only checks metric availability.
    request["acceptance_criteria"] = [
        {
            "criterion_id": name,
            "metric": name,
            "operator": direction,
            "threshold": threshold,
            "scope": "end_to_end",
            "unit": "1",
            "required": True,
        }
        for name, direction, threshold in (
            ("roc_auc", "gte", 0.9),
            ("f1", "gte", 0.5),
            ("false_positive_rate", "lte", 1.0),
        )
    ]
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        preflight = client.post(
            "/datasets/validate",
            json={
                "contract_id": "window-anomaly-v1",
                "artifact": request["data_bindings"]["detector.training_data"],
                "parameters": request["recipe_snapshot"]["nodes"][0]["parameters"],
            },
        )
        assert preflight.status_code == 200, preflight.text
        assert preflight.json()["valid"] is True
        assert any(
            finding["code"] == "DATASET_ANOMALY_SEMANTICS_UNVERIFIED"
            for finding in preflight.json()["findings"]
        )

        response = client.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        reference = response.json()
        assert reference["delivery_capability"]["delivery_type"] == "offline_anomaly_detector"
        info = _wait(client, reference["job_id"])
        assert info["status"] == "succeeded", info.get("error")
        assert info["summary"]["execution_shape"] == "anomaly_detection"
        assert info["summary"]["component"] == "TransformerAnomalyDetector"
        assert info["summary"]["delivery_type"] == "offline_anomaly_detector"
        assert info["acceptance_status"] == "passed"
        assert info["acceptance"]["publishable"] is True

        stages = client.get(f"/jobs/{reference['job_id']}/stages").json()
        assert len(stages) == 1
        assert stages[0]["status"] == "succeeded"
        assert stages[0]["component"] == "TransformerAnomalyDetector"
        assert stages[0]["execution_runtime"]["executor"] == "node_process"
        assert stages[0]["output_artifacts"]["anomaly_scores"]["format"] == "onnx"

        card_response = client.get(f"/jobs/{reference['job_id']}/card")
        assert card_response.status_code == 200, card_response.text
        card = card_response.json()
        assert card["architecture"] == "TransformerAnomalyDetector"
        assert card["model_contract"]["execution_shape"] == "anomaly_detection"
        assert card["acceptance"] == info["acceptance"]
        assert card["evaluation"]["source"] == "test_windows_only"
        assert card["evaluation"]["sample_count"] == len(arrays["test_labels"])
        assert card["evaluation"]["per_variable"] == {}
        assert card["normalization"]["source"] == "train_windows_only"
        np.testing.assert_allclose(
            card["normalization"]["mean"],
            arrays["train_windows"].mean(axis=(0, 1)),
            rtol=1e-5,
            atol=1e-5,
        )
        np.testing.assert_allclose(
            card["normalization"]["scale"],
            arrays["train_windows"].std(axis=(0, 1)),
            rtol=1e-5,
            atol=1e-5,
        )
        assert card["extra"]["calibration"]["source"] == "calibration_windows_only"

        model_response = client.get(f"/jobs/{reference['job_id']}/model")
        assert model_response.status_code == 200, model_response.text
        model = onnx.load_from_string(model_response.content)
        onnx.checker.check_model(model)
        assert len(model.graph.input) == len(model.graph.output) == 1
        assert model.graph.input[0].type.tensor_type.shape.dim[-1].dim_value == 24
        assert model.graph.output[0].type.tensor_type.shape.dim[-1].dim_value == 2
        downloaded = tmp_path / "downloaded-detector.onnx"
        downloaded.write_bytes(model_response.content)
        assert client.get(f"/jobs/{reference['job_id']}/bundle").status_code == 404

    engine = InferenceEngine()
    registered = engine.register_model("detector", str(downloaded))
    assert registered.kind == "stateless"
    assert registered.input_dim == 24 and registered.output_dim == 2
    physical_inputs = arrays["test_windows"].reshape(12, 24)
    predictions, latency = engine.predict("detector", physical_inputs)
    assert predictions.shape == (12, 2)
    assert np.isfinite(predictions).all()
    assert latency > 0
    assert set(np.unique(predictions[:, 1])) <= {0.0, 1.0}
    np.testing.assert_array_equal(
        predictions[:, 1],
        predictions[:, 0] > info["summary"]["threshold"],
    )
    calibration_predictions, _ = engine.predict(
        "detector",
        arrays["calibration_windows"].reshape(12, 24),
    )
    expected_threshold = np.quantile(calibration_predictions[:, 0], 0.95)
    assert info["summary"]["threshold"] == pytest.approx(expected_threshold, rel=1e-4, abs=1e-4)
    # Dynamic batch sizes and independent single-window requests must agree.
    single, _ = engine.predict("detector", physical_inputs[0])
    np.testing.assert_allclose(single[0], predictions[0], rtol=1e-5, atol=1e-5)
    measured = _classification_metrics(arrays["test_labels"], predictions)
    for name, actual in measured.items():
        assert info["summary"][name] == pytest.approx(actual, abs=1e-6)
    for criterion in info["acceptance"]["criteria"]:
        assert criterion["actual"] == pytest.approx(measured[criterion["metric"]], abs=1e-6)


def test_anomaly_capabilities_expose_offline_window_and_device_contract(tmp_path):
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        component = next(
            item
            for item in client.get("/capabilities/components").json()["components"]
            if item["component"] == "TransformerAnomalyDetector"
        )
        assert component["status"] == "production"
        assert component["trainable"] is True
        assert component["node_contracts_complete"] is True
        assert component["export_formats"] == ["onnx"]
        assert component["planned_formats"] == []
        assert component["readiness_checks"] == []
        assert "threshold_quantile" in component["parameter_schema"]["properties"]

        result = client.post("/model-graphs/validate", json={"graph": _recipe()})
        assert result.status_code == 200, result.text
        profile = result.json()
        assert profile["production_ready"] is True
        assert profile["execution_shape"] == "anomaly_detection"
        delivery = profile["delivery_capability"]
        assert delivery["delivery_type"] == "offline_anomaly_detector"
        assert delivery["downloadable_formats"] == ["onnx"]
        assert delivery["planned_formats"] == []
        assert delivery["readiness_checks"] == []

        devices = client.get("/capabilities/devices").json()
        assert "anomaly_detection" in devices["gpu_accelerated_execution_shapes"]
        assert "TransformerAnomalyDetector" in devices["gpu_accelerated_components"]
        metrics = {
            item["metric"]: item
            for item in client.get("/capabilities/acceptance-metrics").json()["metrics"]
        }
        for name in ("roc_auc", "precision", "recall", "f1", "false_positive_rate"):
            assert metrics[name]["operator"] == ("lte" if name == "false_positive_rate" else "gte")
            assert metrics[name]["fixed_unit"] == "1"
            assert metrics[name]["supported_scopes"] == ["end_to_end"]


@pytest.mark.parametrize("delivery_format", ["fmu", "bundle"])
def test_anomaly_unsupported_delivery_is_rejected_before_job_creation(tmp_path, delivery_format):
    request = _request(tmp_path / "not-read.npz")
    request["requested_delivery_format"] = delivery_format
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "DELIVERY_FORMAT_UNSUPPORTED"
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("overrides", [{"epochs": 3}, {"export_onnx": False}])
def test_anomaly_run_overrides_are_rejected_before_job_creation(tmp_path, overrides):
    request = _request(tmp_path / "not-read.npz")
    request["overrides"] = overrides
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
        assert response.json()["error"]["location"]["field"] == "overrides"
        assert client.get("/jobs").json()["jobs"] == []


def test_anomaly_cuda_admission_uses_catalog_without_running_gpu_training(tmp_path):
    properties = SimpleNamespace(name="Test CUDA", total_memory=1024**3, major=8, minor=0)
    cuda = SimpleNamespace(
        is_available=lambda: True,
        device_count=lambda: 1,
        get_device_properties=lambda index: properties,
    )
    runtime = ComputeDeviceRuntime(
        SimpleNamespace(
            __version__="test",
            version=SimpleNamespace(cuda="12.1"),
            cuda=cuda,
        )
    )
    request = _request(tmp_path / "not-read.npz")
    request["device"] = "gpu"
    # Admission only: the fake runner records the selected resource and performs
    # no training, allowing this test to run on a CPU-only developer machine.
    app = create_app(
        jobs_dir=tmp_path / "jobs",
        compute_devices=runtime,
        runner=lambda context: {"selected_device": context.device},
    )
    with TestClient(app) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        info = _wait(client, response.json()["job_id"])
        assert info["status"] == "succeeded"
        assert info["device"] == "cuda:0"
        assert info["summary"]["selected_device"] == "cuda:0"
