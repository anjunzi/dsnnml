"""LSTM Shape reporting is independent of model allocation and job lifecycle."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.domain.test_lstm_model_shapes import parameters


@pytest.mark.parametrize("mode", ["forward", "step"])
@pytest.mark.parametrize("designed", [False, True])
def test_lstm_http_no_runtime_or_persistent_side_effects(tmp_path, monkeypatch, mode, designed):
    import torch

    from dsnnml.service.compute_device import ComputeDeviceRuntime

    def forbidden(*args, **kwargs):
        pytest.fail("static Shape attempted runtime work")

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        monkeypatch.setattr(torch.nn.Module, "__init__", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
        monkeypatch.setattr(ComputeDeviceRuntime, "resolve", forbidden)
        monkeypatch.setattr("dsnnml.service.dataset_validation.validate_dataset_artifact", forbidden)
        before = {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        response = client.post("/model-architectures/infer-shapes", json={
            "component": "LSTMBlackbox", "parameters": parameters(designed), "mode": mode})
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["valid"] and report["mode"] == mode and report["parameter_count"] == 618
        assert report["output_shapes"]["predictions"] == (["B", "T", 2] if mode == "forward" else [1, 2])
        assert not report["dispatch_authorized"] and not report["side_effects"]
        assert before == {p.relative_to(tmp_path): p.read_bytes() for p in tmp_path.rglob("*") if p.is_file()}
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []


@pytest.mark.parametrize("extra,status,field", [
    ({"task_dimensions": {"batch": 2}}, 200, "task_dimensions.batch"),
    ({"task_dimensions": {"sequence_length": 2}}, 200, "task_dimensions"),
    ({"task_dimensions": {"sequence_length": True}}, 422, None),
    ({"mode": "invalid"}, 422, None),
    ({"component": "CNNFieldEncoder"}, 200, "mode"),
])
def test_http_strict_modes_and_dimensions(tmp_path, extra, status, field):
    body = {"component": "LSTMBlackbox", "parameters": parameters(), "mode": "step"}
    body.update(extra)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/model-architectures/infer-shapes", json=body)
    assert response.status_code == status, response.text
    if status == 200:
        assert not response.json()["valid"]
        assert response.json()["error_items"][0]["location"]["field"] == field
