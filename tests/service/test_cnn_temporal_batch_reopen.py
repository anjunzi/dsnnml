"""Fresh/retrain batch recovery across service objects, not machine hard exit."""

import json
from functools import partial

import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_api import request_body as request_body  # noqa: F401
from tests.service.test_cnn_temporal_batch_training import OPTIONS
from tests.service.test_cnn_temporal_component_recovery import _failure_backend
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source  # noqa: F401


def runtime(root):
    return json.loads((root / "cnn_temporal_runtime.json").read_text(encoding="utf-8"))


def test_fresh_retrain_first_batch_service_reopen(trained_source, request_body, monkeypatch):  # noqa: F811
    request_body["recipe_snapshot"]["nodes"][1]["parameters"] = dict(OPTIONS, checkpoint_interval_batches=1)
    request_body["initialization_policy"] = "fresh"
    jobs = trained_source.parent
    parent_before = files(trained_source)
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/production-orders", json=request_body)
        assert response.status_code == 202, response.text
        direct = response.json()["job_id"]
        first_order = response.json()["order_id"]
        assert _wait(client, direct)["status"] == "succeeded"
        expected = client.get(f"/jobs/{direct}/card").json()
        expected_weights = torch.load(expected["artifacts"]["checkpoint"], weights_only=True)["state_dict"]
        direct_before = files(jobs / direct)
        from dsnnml.service import cnn_temporal_execution
        with monkeypatch.context() as patch:
            patch.setattr(cnn_temporal_execution, "NodeProcessExecutionBackend",
                          partial(_failure_backend, expected_progress=(0, 1)))
            response = client.post(f"/jobs/{direct}/retrain", json={"idempotency_key": "batch-fresh-copy"})
            assert response.status_code == 202, response.text
            source, fresh_order = response.json()["job_id"], response.json()["order_id"]
            failed = _wait(client, source)
            assert failed["status"] == "failed" and "failure after durable progress" in failed["error"], failed
        assert fresh_order != first_order
        pointer, = (jobs / source / "cnn_temporal_training").glob("*-resume.json")
        manifest = json.loads(pointer.read_text(encoding="utf-8"))
        progress = torch.load(pointer.parent / manifest["checkpoint_file"], weights_only=True)
        assert progress["training"]["context"]["initialization"]["order_id"] == fresh_order
        assert runtime(jobs / source)["initialization"]["order_id"] == fresh_order
        starts = [e for e in client.get(f"/jobs/{source}/events").json() if e["event"] == "run_start"]
        assert starts[-1]["resume_status"] == "not_requested"
        assert starts[-1]["resumed_from_epoch"] == starts[-1]["resumed_from_batch"] == 0
        before = files(jobs / source)
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "batch-owned-retry"})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        actual = _wait(client, target)
        assert actual["status"] == "succeeded", actual
        assert actual["order_id"] == fresh_order
        card = client.get(f"/jobs/{target}/card").json()
        for info in (actual["summary"], card["training"]):
            assert info["resumed_from_epoch"] == 0 and info["resumed_from_batch"] == 1
            assert info["resume_source_job_id"] == source and info["checkpoint_interval_batches"] == 1
        weights = torch.load(card["artifacts"]["checkpoint"], weights_only=True)["state_dict"]
        assert card["training"]["history"] == expected["training"]["history"]
        assert set(weights) == set(expected_weights)
        assert all(torch.equal(value, weights[key]) for key, value in expected_weights.items())
        assert runtime(jobs / target)["initialization"]["order_id"] == fresh_order
        stages = client.get(f"/jobs/{target}/stages").json()
        assert len(stages) == 2 and all(s["execution_runtime"]["executor"] == "node_process" for s in stages)
        inspected = client.post(f"/jobs/{target}/cnn-temporal-artifacts/validate")
        assert inspected.status_code == 200 and inspected.json()["status"] == "files_verified", inspected.text
        assert client.get(f"/jobs/{target}/model").status_code == 200
        repeated = client.post(f"/jobs/{direct}/retrain", json={"idempotency_key": "batch-fresh-copy"})
        assert repeated.status_code == 202 and repeated.json()["job_id"] == target, repeated.text
        assert files(jobs / source) == before and files(jobs / direct) == direct_before
        assert files(trained_source) == parent_before
