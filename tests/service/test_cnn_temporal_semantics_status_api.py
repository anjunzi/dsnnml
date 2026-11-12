"""Public non-success observation using a real input failure before training."""

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _request, _wait
from tests.service.test_cnn_temporal_source import files


def test_failed_run_is_not_semantically_qualified_or_changed(tmp_path):
    dataset = tmp_path / "invalid-owned.npz"
    dataset.write_bytes(b"owned invalid NPZ: no training data")
    request = _request(dataset)
    request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    request["delivery_options"] = {"onnx_simplify": False, "fmu_readiness_check": False}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        submitted = client.post("/production-orders", json=request)
        assert submitted.status_code == 202, submitted.text
        job = submitted.json()["job_id"]
        assert _wait(client, job)["status"] == "failed"
        root = tmp_path / "jobs" / job
        before = files(root)
        info, events = client.get(f"/jobs/{job}").json(), client.get(f"/jobs/{job}/events").json()
        response = client.post(f"/jobs/{job}/cnn-temporal-semantics/validate")
        assert response.status_code == 200, response.text
        report = response.json()
        assert report["status"] == "not_checked" and report["issues"][0]["code"] == "RUN_NOT_SUCCEEDED"
        assert report["checks"] == [] and report["feature_shape"] is None
        assert report["training_performed"] is report["cleanup_allowed"] is False
        assert client.get(f"/jobs/{job}").json() == info
        assert client.get(f"/jobs/{job}/events").json() == events
        assert files(root) == before
