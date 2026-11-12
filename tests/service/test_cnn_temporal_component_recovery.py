"""Actual HTTP recovery preserves saved definitions and durable CPU progress."""

import json
import os
from functools import partial
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_execution_backend import NodeProcessExecutionBackend
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_api import inline_runner
from tests.service.test_cnn_temporal_api import request_body as request_body
from tests.service.test_cnn_temporal_component_api import custom_request
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source


def _fail_at_progress(context, expected_progress):
    """Inject the storage fault in the real supervised worker, not its parent."""
    from dsnnml.service.cnn_temporal_execution import execute_cnn_temporal_node

    replace = os.replace
    failed = []

    def fail_after_durable_progress(src, dst):
        result = replace(src, dst)
        path = Path(dst)
        if not failed and path.parent.name == "cnn_temporal_training" and path.name.endswith("-resume.json"):
            manifest = json.loads(path.read_text(encoding="utf-8"))
            if (manifest["completed_epoch"], manifest.get("completed_batches", 0)) == expected_progress:
                failed.append(path)
                raise OSError("test storage returned failure after durable progress manifest")
        return result

    os.replace = fail_after_durable_progress
    try:
        return execute_cnn_temporal_node(context)
    finally:
        os.replace = replace


def _failure_registry(component, expected_progress):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_fail_at_progress, expected_progress=expected_progress)))
    return registry


def _failure_backend(unused_factory, expected_progress):
    return NodeProcessExecutionBackend(partial(_failure_registry, expected_progress=expected_progress))


def saved_parameters(body, *, interval=0):
    parameters = body["recipe_snapshot"]["nodes"][1]["parameters"]
    parameters.pop("hidden_dims")
    parameters.pop("dropout")
    definition = custom_request()["graph"]["nodes"][1]["parameters"]["component_definition"]
    parameters.update(component_definition=definition, epochs=2, checkpoint_interval_batches=interval)
    return definition


def downloaded_prediction(client, job):
    response = client.get("/jobs/" + job + "/model")
    assert response.status_code == 200, response.text
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(response.content, sess_options=options, providers=["CPUExecutionProvider"])
    width = session.get_inputs()[0].shape[1]
    inputs = np.stack([np.zeros(width, dtype=np.float32), np.ones(width, dtype=np.float32)])
    result = session.run(None, {"grid_history": inputs})[0]
    assert np.isfinite(result).all()
    return result


@pytest.mark.parametrize("point", ["epoch", "batch", "completed"])
def test_saved_component_recovers_durable_progress_without_repeating_updates(trained_source, request_body, monkeypatch, point):
    interval = 0 if point == "epoch" else 1
    definition = saved_parameters(request_body, interval=interval)
    encoder_before = files(trained_source)
    expected_progress = {"epoch": (1, 0), "batch": (0, 1), "completed": (2, 0)}[point]
    from dsnnml.service import cnn_temporal_execution, ordinary_process_authority
    from dsnnml.service.order_repository import ProductionOrderRepository

    # Default recovery requires authentic durable launch/stop evidence. Never
    # fabricate that authority for an old inline source to satisfy this test.
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        baseline = client.post("/production-orders", json=request_body)
        assert baseline.status_code == 202, baseline.text
        baseline_id = baseline.json()["job_id"]
        assert _wait(client, baseline_id)["status"] == "succeeded"
        expected = client.get("/jobs/" + baseline_id + "/card").json()
        prediction = downloaded_prediction(client, baseline_id)
        with monkeypatch.context() as patch:
            patch.setattr(cnn_temporal_execution, "NodeProcessExecutionBackend",
                          partial(_failure_backend, expected_progress=expected_progress))
            response = client.post("/production-orders", json=request_body)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = _wait(client, source)
            assert failed["status"] == "failed", failed
            assert "test storage returned failure after durable progress manifest" in failed["error"]
        authority = ProductionOrderRepository(trained_source.parent).get_run(source)[ordinary_process_authority.FIELD]
        assert authority["returned"] is True
        if not authority["processes"]:
            # Keep this regression red while recording the user-visible gate,
            # rather than treating invocation return as proof of child stop.
            preserved = files(trained_source.parent / source)
            count = len(client.get("/jobs").json()["jobs"])
            denied = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "missing-launch-proof"})
            assert denied.status_code == 409, denied.text
            assert denied.json()["error"]["code"] == "RECOVERY_STOP_UNVERIFIED", denied.text
            assert len(client.get("/jobs").json()["jobs"]) == count
            assert files(trained_source.parent / source) == preserved
            pytest.fail("supervised CNN-temporal source has empty launch inventory; actual HTTP retry rejected: " + denied.text)
        assert all(process["state"] == "stopped" for process in authority["processes"].values())
        assert client.get("/jobs/" + source + "/model").status_code == 409
        source_before = files(trained_source.parent / source)

    # Reopen the service and use real node processes for incomplete recovery.
    # Completed recovery stays inline solely for the optimizer-update guard.
    options = {"runner": inline_runner()} if point == "completed" else {}
    with TestClient(create_app(jobs_dir=trained_source.parent, **options)) as client:
        with monkeypatch.context() as patch:
            if point == "completed":
                def forbidden_update(*args, **kwargs):
                    pytest.fail("completed saved-component recovery performed an optimizer update")
                patch.setattr(torch.optim.Adam, "step", forbidden_update)
            response = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "saved-component-retry"})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = _wait(client, target)
            assert result["status"] == "succeeded", result
        card = client.get("/jobs/" + target + "/card")
        assert card.status_code == 200, card.text
        training = card.json()["training"]
        assert (training["resumed_from_epoch"], training["resumed_from_batch"]) == expected_progress
        assert training["checkpoint_interval_batches"] == interval
        assert training["resume_source_job_id"] == source
        assert training["history"] == expected["training"]["history"]
        assert card.json()["extra"]["training_parameters"]["component_definition"] == definition
        events = client.get("/jobs/" + target + "/events").json()
        assert [event["epoch"] for event in events if event["event"] == "epoch"] == list(range(expected_progress[0] + 1, 3))
        np.testing.assert_array_equal(downloaded_prediction(client, target), prediction)
        inspected = client.post("/jobs/" + target + "/cnn-temporal-artifacts/validate")
        assert inspected.status_code == 200 and inspected.json()["status"] == "files_verified", inspected.text
        if point != "completed":
            stages = client.get("/jobs/" + target + "/stages").json()
            assert len(stages) == 2 and all(s["execution_runtime"]["executor"] == "node_process" for s in stages)
        count = len(client.get("/jobs").json()["jobs"])
        replay = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "saved-component-retry"})
        assert replay.status_code == 202 and replay.json()["job_id"] == target
        assert len(client.get("/jobs").json()["jobs"]) == count
        assert files(trained_source.parent / source) == source_before
        assert files(trained_source) == encoder_before
