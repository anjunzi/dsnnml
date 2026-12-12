"""Public analysis requests must not read unregistered maintenance data."""
import hashlib
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_coverage_parquet import request
from tests.service.test_coverage_source import request as npz_request
from tests.service.test_managed_production_inputs import protected as protected


def test_parquet_coverage_refuses_protected_input_without_report(tmp_path, protected):
    body = request(protected)
    original = (protected / "timeseries.parquet").read_bytes()
    with TestClient(create_app(jobs_dir=tmp_path / "independent")) as api:
        response = api.post("/coverage/parquet/evaluate", json=body)
        assert response.status_code == 422, response.text
        assert response.json()["error"]["code"] == "COVERAGE_PARQUET_INVALID"
        assert api.post("/coverage/parquet/reports", json=body).status_code == 422
        assert api.get("/jobs").json()["jobs"] == []
    assert (protected / "timeseries.parquet").read_bytes() == original


def test_npz_coverage_refuses_protected_input_without_report(tmp_path, protected):
    body = npz_request(protected)
    original = (protected / "source.npz").read_bytes()
    with TestClient(create_app(jobs_dir=tmp_path / "independent")) as api:
        response = api.post("/coverage/sources/evaluate", json=body)
        assert response.status_code == 422, response.text
        assert api.post("/coverage/sources/reports", json=body).status_code == 422
        assert api.get("/jobs").json()["jobs"] == []
    assert (protected / "source.npz").read_bytes() == original


def test_sensitivity_refuses_newly_protected_model_after_positive_control(trained_source):
    source = trained_source
    model = source / "onnx" / "blackbox_step.onnx"
    original = model.read_bytes()
    body = dict(model_sha256=hashlib.sha256(original).hexdigest(),
        analysis=dict(method="morris", bounds=[[0, 1]] * 24,
                      input_names=[f"x{i}" for i in range(24)], sample_count=2),
        selection=dict(output_index=0, input_units=["1"] * 24, output_name="output0", output_unit="1"))
    with TestClient(create_app(jobs_dir=source.parent)) as api:
        url = f"/sensitivity/sources/{source.name}/evaluate"
        baseline = api.post(url, json=body)
        assert baseline.status_code == 200, baseline.text
        before = api.get("/jobs").json()
        # Fault in this fresh synthetic source only; retain marker as evidence.
        with (model.parent / ".maintainer-store.json").open("x") as stream:
            stream.write('{"contract":"unverifiable-synthetic-storage"}')
        rejected = api.post(url, json=body)
        assert rejected.status_code == 409, rejected.text
        assert api.get("/jobs").json() == before
    assert model.read_bytes() == original


@pytest.mark.parametrize("kind", ["parquet", "npz"])
def test_storage_change_at_final_read_does_not_publish_report(tmp_path, monkeypatch, kind):
    data = tmp_path / "data"
    data.mkdir()
    body = request(data) if kind == "parquet" else npz_request(data)
    target = data / ("timeseries.parquet" if kind == "parquet" else "source.npz")
    original = target.read_bytes()
    original_open = Path.open
    reads = []

    def observe(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if path == target and mode == "rb":
            reads.append(1)
            if len(reads) == 2:
                with original_open(data / ".maintainer-store.json", "x") as stream:
                    stream.write('{"contract":"unverifiable-synthetic-storage"}')
        return original_open(path, *args, **kwargs)

    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
        with monkeypatch.context() as files:
            files.setattr(Path, "open", observe)
            endpoint = "/coverage/parquet/reports" if kind == "parquet" else "/coverage/sources/reports"
            response = api.post(endpoint, json=body)
        assert len(reads) == 2
        assert response.status_code == 422, response.text
        assert "report_id" not in response.json()
        assert api.get("/jobs").json()["jobs"] == []
    assert target.read_bytes() == original
