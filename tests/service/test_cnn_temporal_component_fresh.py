"""Saved definitions survive fresh orders without inheriting LSTM progress."""

import json
import os
from pathlib import Path

import numpy as np
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_api import inline_runner
from tests.service.test_cnn_temporal_api import request_body as request_body
from tests.service.test_cnn_temporal_component_recovery import (
    downloaded_prediction,
    saved_parameters,
)
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source


def test_saved_component_fresh_copy_and_owned_retry_keep_separate_orders(trained_source, request_body, monkeypatch):
    definition = saved_parameters(request_body)
    request_body["initialization_policy"] = "fresh"
    encoder_before = files(trained_source)
    replace = os.replace

    def fail_after_epoch(src, dst):
        result = replace(src, dst)
        path = Path(dst)
        if path.parent.name == "cnn_temporal_training" and path.name.endswith("-resume.json"):
            if json.loads(path.read_text(encoding="utf-8"))["completed_epoch"] == 1:
                raise OSError("test fresh order failed after first durable epoch")
        return result

    with TestClient(create_app(jobs_dir=trained_source.parent, runner=inline_runner())) as client:
        submitted = client.post("/production-orders", json=request_body)
        assert submitted.status_code == 202, submitted.text
        parent, order = submitted.json()["job_id"], submitted.json()["order_id"]
        assert _wait(client, parent)["status"] == "succeeded"
        parent_card = client.get("/jobs/" + parent + "/card").json()
        parent_before = files(trained_source.parent / parent)
        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", fail_after_epoch)
            fresh = client.post("/jobs/" + parent + "/retrain", json={"idempotency_key": "new-saved-order"})
            assert fresh.status_code == 202, fresh.text
            source, new_order = fresh.json()["job_id"], fresh.json()["order_id"]
            assert new_order != order and source != parent
            assert _wait(client, source)["status"] == "failed"
        starts = [e for e in client.get("/jobs/" + source + "/events").json() if e["event"] == "run_start"]
        assert starts and starts[-1]["resumed_from_epoch"] == 0
        source_before = files(trained_source.parent / source)
        retried = client.post("/jobs/" + source + "/retry", json={"idempotency_key": "same-new-order"})
        assert retried.status_code == 202, retried.text
        child = retried.json()["job_id"]
        result = _wait(client, child)
        assert result["status"] == "succeeded", result
        assert result["order_id"] == new_order
        card = client.get("/jobs/" + child + "/card").json()
        assert card["extra"]["training_parameters"]["component_definition"] == definition
        assert card["training"]["resumed_from_epoch"] == 1
        assert card["training"]["history"] == parent_card["training"]["history"]
        assert [e["epoch"] for e in client.get("/jobs/" + child + "/events").json() if e["event"] == "epoch"] == [2]
        np.testing.assert_array_equal(downloaded_prediction(client, child), downloaded_prediction(client, parent))
        replay = client.post("/jobs/" + parent + "/retrain", json={"idempotency_key": "new-saved-order"})
        assert replay.status_code == 202 and replay.json()["job_id"] == child
        assert replay.json()["order_id"] == new_order
        assert files(trained_source.parent / source) == source_before
        assert files(trained_source.parent / parent) == parent_before
        assert files(trained_source) == encoder_before


def test_saved_component_fresh_copy_uses_real_spawned_nodes(trained_source, request_body):
    definition = saved_parameters(request_body)
    request_body["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 1
    before = files(trained_source)
    with TestClient(create_app(jobs_dir=trained_source.parent)) as client:
        response = client.post("/production-orders", json=request_body)
        assert response.status_code == 202, response.text
        parent = response.json()["job_id"]
        assert _wait(client, parent)["status"] == "succeeded"
        copied = client.post("/jobs/" + parent + "/retrain", json={"idempotency_key": "spawned-saved-copy"})
        assert copied.status_code == 202 and copied.json()["order_id"] != response.json()["order_id"], copied.text
        target = copied.json()["job_id"]
        result = _wait(client, target)
        assert result["status"] == "succeeded", result
        card = client.get("/jobs/" + target + "/card").json()
        assert card["extra"]["training_parameters"]["component_definition"] == definition
        assert card["training"]["resumed_from_epoch"] == 0
        assert [e["epoch"] for e in client.get("/jobs/" + target + "/events").json() if e["event"] == "epoch"] == [1]
        stages = client.get("/jobs/" + target + "/stages")
        assert stages.status_code == 200, stages.text
        assert len(stages.json()) == 2 and all(s["execution_runtime"]["executor"] == "node_process" for s in stages.json())
        assert downloaded_prediction(client, target).shape[0] == 2
        inspected = client.post("/jobs/" + target + "/cnn-temporal-artifacts/validate")
        assert inspected.status_code == 200 and inspected.json()["status"] == "files_verified", inspected.text
        assert files(trained_source) == before
