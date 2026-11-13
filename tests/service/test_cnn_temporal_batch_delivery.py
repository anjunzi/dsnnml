"""Two failed deliveries retain complete training without extra Adam updates."""

import json
from functools import partial

import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.cnn_temporal_delivery_fault import backend
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_api import request_body as request_body  # noqa: F401
from tests.service.test_cnn_temporal_batch_training import OPTIONS
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source  # noqa: F401


def progress(root):
    path, = (root / "cnn_temporal_training").glob("*-resume.json")
    manifest = json.loads(path.read_text(encoding="utf-8"))
    assert manifest["completed_epoch"] == 2 and manifest["completed_batches"] == 0
    return torch.load(path.parent / manifest["checkpoint_file"], weights_only=True)["training"]


def test_two_delivery_failures_then_reopen_no_extra_training(trained_source, request_body, monkeypatch):  # noqa: F811
    from dsnnml.service import cnn_temporal_execution

    request_body["recipe_snapshot"]["nodes"][1]["parameters"] = dict(OPTIONS, checkpoint_interval_batches=1)
    jobs, parent_before = trained_source.parent, files(trained_source)
    with TestClient(create_app(jobs_dir=jobs)) as client:
        with monkeypatch.context() as patch:
            patch.setattr(cnn_temporal_execution, "NodeProcessExecutionBackend", backend)
            response = client.post("/production-orders", json=request_body)
            assert response.status_code == 202, response.text
            first = response.json()["job_id"]
            status = _wait(client, first)
            assert status["status"] == "failed" and "delivery failure" in status["error"], status
            expected = progress(jobs / first)
            first_before = files(jobs / first)
            patch.setattr(cnn_temporal_execution, "NodeProcessExecutionBackend",
                          partial(backend, forbid_updates=True))
            response = client.post(f"/jobs/{first}/retry", json={})
            assert response.status_code == 202, response.text
            second = response.json()["job_id"]
            status = _wait(client, second)
            assert status["status"] == "failed" and "delivery failure" in status["error"], status
            assert progress(jobs / second)["history"] == expected["history"]
            assert not [e for e in client.get(f"/jobs/{second}/events").json() if e["event"] == "epoch"]
            assert client.get(f"/jobs/{second}/model").status_code == 409
            second_before = files(jobs / second)
    monkeypatch.setattr(cnn_temporal_execution, "NodeProcessExecutionBackend",
                        partial(backend, fail_delivery=False, forbid_updates=True))
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post(f"/jobs/{second}/retry", json={})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        status = _wait(client, target)
        assert status["status"] == "succeeded", status
        card = client.get(f"/jobs/{target}/card").json()
        assert card["training"]["history"] == expected["history"]
        for item in (status["summary"], card["training"]):
            assert item["resumed_from_epoch"] == 2 and item["resumed_from_batch"] == 0
            assert item["resume_source_job_id"] == second
        assert not [e for e in client.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
        actual = torch.load(card["artifacts"]["checkpoint"], weights_only=True)["state_dict"]
        assert set(actual) == set(expected["best_state_dict"])
        assert all(torch.equal(value, actual[key]) for key, value in expected["best_state_dict"].items())
        assert progress(jobs / target)["history"] == expected["history"]
        assert client.get(f"/jobs/{target}/model").status_code == 200
        assert files(jobs / first) == first_before and files(jobs / second) == second_before
        assert files(trained_source) == parent_before
