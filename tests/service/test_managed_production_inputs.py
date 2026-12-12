"""Existing HTTP preflight must not read another maintenance task store."""
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_production_order_preflight import _request, _write_dataset


@pytest.fixture
def protected(tmp_path):
    protected = tmp_path / "protected"
    result = subprocess.run(
        [sys.executable, "-B", "-m", "scripts.maintainer_supervisor", "init",
         "--root", str(tmp_path / "control"), "--jobs", str(protected), "--maintenance"],
        cwd=str(Path(__file__).resolve().parents[2]), capture_output=True, text=True, timeout=15,
    )
    assert result.returncode == 0, result.stderr
    return protected


def test_unregistered_preflight_refuses_maintenance_dataset(tmp_path, protected):
    dataset = protected / "cnn.npz"
    _write_dataset(dataset)
    with TestClient(create_app(jobs_dir=tmp_path / "independent")) as client:
        response = client.post("/production-orders/validate", json=_request(dataset))
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["valid"] is False
        assert report["submission_ready"] is False
        assert "维护任务卷" in response.text
        assert report["dataset_validations"] == []
        assert client.get("/production-orders").json()["orders"] == []
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("variant", ["missing", "damaged", "file_link", "directory_link"])
def test_preflight_refuses_before_data_validation(tmp_path, protected, variant):
    dataset = protected / "cnn.npz"
    if variant != "missing":
        dataset.write_bytes(b"synthetic invalid NPZ: must not be interpreted")
    if variant == "file_link":
        alias = tmp_path / "alias.npz"
        alias.symlink_to(dataset)
        dataset = alias
    if variant == "directory_link":
        alias = tmp_path / "alias"
        alias.symlink_to(protected, target_is_directory=True)
        dataset = alias / "cnn.npz"
    with TestClient(create_app(jobs_dir=tmp_path / "independent")) as client:
        response = client.post("/production-orders/validate", json=_request(dataset))
        assert response.status_code == 200, response.text
        assert response.json()["valid"] is False
        assert "维护任务卷" in response.text
        assert response.json()["dataset_validations"] == []
        assert client.get("/jobs").json()["jobs"] == []


def test_submission_refuses_without_reserving_order_or_job(tmp_path, protected):
    dataset = protected / "cnn.npz"
    dataset.write_bytes(b"must not be read or dispatched")
    with TestClient(create_app(jobs_dir=tmp_path / "independent")) as client:
        response = client.post("/production-orders", json=_request(dataset))
        assert response.status_code == 422, response.text
        assert "维护任务卷" in response.text
        assert client.get("/production-orders").json()["orders"] == []
        assert client.get("/jobs").json()["jobs"] == []


def test_detached_data_copy_remains_valid(tmp_path, protected):
    dataset = protected / "cnn.npz"
    _write_dataset(dataset)
    copy = tmp_path / "independent-data.npz"
    copy.write_bytes(dataset.read_bytes())
    with TestClient(create_app(jobs_dir=tmp_path / "independent")) as client:
        response = client.post("/production-orders/validate", json=_request(copy))
        assert response.status_code == 200, response.text
        assert response.json()["valid"] is True
        assert response.json()["submission_ready"] is True
        assert client.get("/jobs").json()["jobs"] == []
