"""Versioned inference state from actual CPU/CUDA production node processes."""

import hashlib

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.models.transformer_anomaly import TransformerAnomalyConfig, TransformerAnomalyDetector
from dsnnml.service.anomaly_snapshot import anomaly_dataset_fingerprint, validate_anomaly_snapshot
from dsnnml.service.app import create_app
from dsnnml.training.anomaly_data import load_anomaly_dataset
from tests.service.test_anomaly_api import _dataset, _request, _wait


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_production_snapshot_has_loaded_data_identity_and_portable_state(tmp_path, device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    path = tmp_path / "windows.npz"
    _dataset(path)
    request = _request(path)
    request["device"] = device
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        job_id = response.json()["job_id"]
        result = _wait(client, job_id)
        assert result["status"] == "succeeded", result.get("error")
        snapshot_path = jobs / job_id / "anomaly/transformer_anomaly.pt"
        payload = torch.load(snapshot_path, map_location="cpu", weights_only=True)
        assert payload["schema_version"] == "2.0"
        fingerprint = anomaly_dataset_fingerprint(load_anomaly_dataset(path))
        assert payload["dataset_fingerprint"] == fingerprint
        with torch.device("meta"):
            model = TransformerAnomalyDetector(TransformerAnomalyConfig(**payload["config"]))
        sensors = request["recipe_snapshot"]["nodes"][0]["parameters"]["sensor_variables"]
        validate_anomaly_snapshot(payload, vars(model.config), sensors, model.state_dict())
        stage = client.get(f"/jobs/{job_id}/stages").json()[0]
        assert stage["execution_runtime"]["executor"] == "node_process"
        assert stage["artifact_integrity"]["checkpoint"]["sha256"] == hashlib.sha256(snapshot_path.read_bytes()).hexdigest()
        assert result["summary"]["dataset_fingerprint"] == fingerprint
        card = client.get(f"/jobs/{job_id}/card").json()
        assert card["extra"]["native_snapshot_schema"] == "2.0"
        assert payload["threshold"] == card["extra"]["calibration"]["threshold"]
        prerequisite = client.get(f"/jobs/{job_id}/candidate-parent-validation").json()
        assert prerequisite["eligible"] and prerequisite["parent_eligibility"] == "not_fully_evaluated"
