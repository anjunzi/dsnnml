"""Actual analysis workers close failed publication without a report receipt."""
import hashlib
import time

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_temporal_source import trained_source as trained_source


def terminal(api, task_id):
    for _ in range(400):
        response = api.get(f"/sensitivity/tasks/{task_id}")
        assert response.status_code == 200, response.text
        status = response.json()
        if status["status"] in ("succeeded", "failed", "canceled"):
            return status
        time.sleep(.1)
    raise AssertionError("synthetic analysis did not finish within 40 seconds")


def test_actual_async_publication_refuses_storage_and_failure_survives_reopen(trained_source):
    source = trained_source
    model = source / "onnx" / "blackbox_step.onnx"
    original = model.read_bytes()
    body = dict(model_sha256=hashlib.sha256(original).hexdigest(),
        analysis=dict(method="morris", bounds=[[0, 1]] * 24,
                      input_names=[f"x{i}" for i in range(24)], sample_count=2),
        selection=dict(output_index=0, input_units=["1"] * 24, output_name="output0", output_unit="1"),
        idempotency_key="normal")
    url = f"/sensitivity/sources/{source.name}/tasks"
    with TestClient(create_app(jobs_dir=source.parent)) as api:
        accepted = api.post(url, json=body)
        assert accepted.status_code == 202, accepted.text
        normal = terminal(api, accepted.json()["task_id"])
        assert normal["status"] == "succeeded", normal
        assert api.get(normal["download_url"]).status_code == 200
        directory = source.parent / "sensitivity_reports"
        reports = {p: p.read_bytes() for p in directory.iterdir()}
        with (directory / ".maintainer-store.json").open("x") as stream:
            stream.write('{"contract":"unverifiable-synthetic-storage"}')
        before = api.get("/jobs").json()
        failed_body = {**body, "idempotency_key": "protected-publication"}
        accepted = api.post(url, json=failed_body)
        assert accepted.status_code == 202, accepted.text
        failed_id = accepted.json()["task_id"]
        failed = terminal(api, failed_id)
        assert failed["status"] == "failed", failed
        assert failed["error_code"] == "ANALYSIS_FAILED"
        assert failed["report_id"] is None and failed["download_url"] is None
        assert api.get(normal["download_url"]).status_code == 409
        assert api.get("/jobs").json() == before
    with TestClient(create_app(jobs_dir=source.parent)) as api:
        assert api.get(f"/sensitivity/tasks/{failed_id}").json()["status"] == "failed"
        replay = api.post(url, json=failed_body)
        assert replay.status_code == 202, replay.text
        assert replay.json()["idempotent_replay"] and replay.json()["task_id"] == failed_id
        assert replay.json()["status"] == "failed" and replay.json()["report_id"] is None
        assert api.get(normal["download_url"]).status_code == 409
        assert api.get("/jobs").json() == before
    assert model.read_bytes() == original
    assert all(p.read_bytes() == value for p, value in reports.items())
