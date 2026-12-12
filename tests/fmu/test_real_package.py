from dsnnml.export.torchscript import torchscript_export
import zipfile

import pytest
import torch

from dsnnml.fmu.packaging import available, build_verified_fmu


@pytest.mark.skipif(not available(), reason="optional real FMU build tools")
def test_real_fmu_native_load_and_parity(tmp_path):
    model = torch.nn.Linear(2, 1).eval()
    torchscript_export(model, torch.zeros(1, 2), str(tmp_path / "model.onnx"),
        input_names=["x"], output_names=["y"], dynamic_axes={"x": {0: "batch"}, "y": {0: "batch"}})
    report = build_verified_fmu(tmp_path / "model.onnx", tmp_path / "model.fmu")
    assert report["native_load_and_steps"] == "passed"
    assert report["production_approved"] is False
    with zipfile.ZipFile(tmp_path / "model.fmu") as archive:
        names = archive.namelist()
        assert "modelDescription.xml" in names
        assert "resources/model.onnx" in names
        assert any(name.startswith("binaries/") and name.endswith((".dll", ".so")) for name in names)


@pytest.mark.skipif(not available(), reason="optional real FMU build tools")
def test_fmu_requested_over_production_api(tmp_path):
    from fastapi.testclient import TestClient

    from dsnnml.service.app import create_app
    from tests.service.test_cnn_api import _dataset, _request, _wait

    data = tmp_path / "data.npz"
    _dataset(data)
    body = _request(data)
    body["requested_delivery_format"] = "fmu"
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        status = _wait(client, job)
        assert status["status"] == "succeeded", status
        assert "fmu" in status["summary"]["delivery_capability"]["available_formats"]
        response = client.get(f"/jobs/{job}/fmu")
        assert response.status_code == 200
        assert response.headers["content-type"] == "application/zip"
        assert response.content.startswith(b"PK")
