"""Transformer batch admission without training or hardware discovery."""

from types import SimpleNamespace

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.anomaly_execution import _parameters
from dsnnml.service.app import create_app
from dsnnml.service.compute_device import ComputeDeviceError, ensure_candidate_device
from tests.service.test_anomaly_api import _recipe


@pytest.mark.parametrize("interval", [0, 1, 3])
def test_graph_and_catalog_advertise_matching_mode(tmp_path, interval):
    graph = _recipe()
    graph["nodes"][0]["parameters"]["checkpoint_interval_batches"] = interval
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        catalog = client.get("/capabilities/components").json()["components"]
        component = next(item for item in catalog if item["component"] == "TransformerAnomalyDetector")
        schema = component["parameter_schema"]["properties"]["checkpoint_interval_batches"]
        assert schema["type"] == "integer"
        assert "CPU" in schema["description_zh"]
        response = client.post("/model-graphs/validate", json={"graph": graph})
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["production_ready"], report
        node = report["training_capabilities"]["recovery"]["nodes"][0]
        assert node["granularities"] == ["completed_batch" if interval else "completed_epoch"]
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("interval", [-1, True, 1.5, "1", None])
def test_invalid_interval_rejected_by_runtime_and_graph(tmp_path, interval):
    graph = _recipe()
    params = graph["nodes"][0]["parameters"]
    params["checkpoint_interval_batches"] = interval
    with pytest.raises(ValueError, match="checkpoint_interval_batches"):
        _parameters(SimpleNamespace(parameters=params))
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        report = client.post("/model-graphs/validate", json={"graph": graph}).json()
        assert not report["production_ready"], report


@pytest.mark.parametrize("device", ["auto", "gpu", "cuda", "cuda:0"])
def test_batch_requires_explicit_cpu(device):
    graph = _recipe()
    graph["nodes"][0]["parameters"]["checkpoint_interval_batches"] = 1
    with pytest.raises(ComputeDeviceError, match="CPU"):
        ensure_candidate_device(graph, device)
    ensure_candidate_device(graph, "cpu")


def test_candidate_batch_still_validates_parent_identity():
    params = _recipe()["nodes"][0]["parameters"]
    params.update(checkpoint_interval_batches=1, incremental={})
    with pytest.raises(ValueError):
        _parameters(SimpleNamespace(parameters=params))
