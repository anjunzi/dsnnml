"""Public three-Run recovery chain; two fitted epochs total, CPU only."""

import hashlib
import os

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.transformer_architecture import (
    STRUCTURAL_FIELDS,
    validate_transformer_definition,
)
from dsnnml.service import anomaly_search_admission as admission
from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD, FIELD
from dsnnml.service.app import create_app
from tests.domain.test_transformer_architecture import draft
from tests.service.test_anomaly_api import _dataset, _request
from tests.service.test_anomaly_recovery_chain import fail_publish_worker, no_training_worker
from tests.service.test_anomaly_stopped_sources import train_one_epoch_then_fail


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job supervision")
@pytest.mark.parametrize("custom", [False, True], ids=["preset", "custom-definition"])
def test_public_retry_of_failed_retry_reuses_completed_candidate(tmp_path, monkeypatch, custom):
    path = tmp_path / "five.npz"
    arrays = _dataset(path)
    arrays["validation_windows"] = np.random.default_rng(123).normal(size=(3, 8, 3)).astype(np.float32)
    np.savez(path, **arrays)
    body = _request(path)
    body.update(order_id="public-chain", idempotency_key="source")
    artifact = body["data_bindings"]["detector.training_data"]
    artifact["metadata"]["contract_id"] = "window-anomaly-search-v1"
    artifact["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    body["recipe_snapshot"]["nodes"][0]["parameters"].update(epochs=2, batch_size=16,
        hpo=dict(search_space={"lr": [.001]}, max_trials=1, timeout_seconds=90, seed=42))
    parameters = body["recipe_snapshot"]["nodes"][0]["parameters"]
    if custom:
        for key in STRUCTURAL_FIELDS:
            parameters.pop(key, None)
        definition = validate_transformer_definition(draft(), require_digest=False)
        parameters["component_definition"] = definition
        parameters["hpo"]["search_space"] = {"component_definition": [definition]}
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        manager = app.state.manager

        def wait(identifier):
            with manager._lock:
                future = manager._futures.get(identifier)
            if future is not None:
                future.result(timeout=60)
            return manager._orders.get_run(identifier)

        original = admission.execute_transformer_node
        monkeypatch.setattr(admission, "execute_transformer_node", train_one_epoch_then_fail)
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        root_id = response.json()["job_id"]
        assert wait(root_id)["status"] == "failed"
        monkeypatch.setattr(admission, "execute_transformer_node", original)

        source_id = root_id
        charges = []
        for attempt, worker in ((2, fail_publish_worker), (3, no_training_worker)):
            monkeypatch.setattr(admission, "_reserved_worker", worker)
            request = {"idempotency_key": "recover", "reason": "public chain"}
            response = client.post(f"/jobs/{source_id}/retry", json=request)
            assert response.status_code == 202, response.text
            identifier = response.json()["job_id"]
            assert identifier != source_id
            final = wait(identifier)
            expected = "failed" if attempt == 2 else "succeeded"
            assert final["status"] == expected, final.get("error")
            assert final["source_job_id"] == source_id
            assert final["root_job_id"] == root_id and final["attempt"] == attempt
            assert final["anomaly_search_recovery_settlement"]["outcome"] == expected
            if attempt == 2:
                assert "publication failure" in str(final["error"])
                assert not (manager.jobs_dir / identifier / "onnx/blackbox_step.onnx").exists()
            else:
                recovery = final["summary"]["hpo"]["recovery"]
                assert recovery["source_run_id"] == source_id
                assert recovery["actions"] == [{"trial": 1, "action": "verify_completed"}]
                assert (manager.jobs_dir / identifier / "onnx/blackbox_step.onnx").is_file()
                if custom:
                    candidate = final["summary"]["hpo"]["trials"][0]["parameters"]
                    assert candidate["component_definition"] == definition
                    assert not set(STRUCTURAL_FIELDS) & set(candidate)
                    snapshot = torch.load(manager.jobs_dir / identifier / "anomaly/transformer_anomaly.pt",
                                          map_location="cpu", weights_only=True)
                    assert snapshot["config"]["component_definition"] == definition
            root = manager._orders.get_run(root_id)
            assert root[EXECUTION_FIELD] is None and root[FIELD]["active"] is None
            charges.append(root[FIELD]["charged_seconds"])
            # The same key is scoped to the direct source; each source replays
            # its own child and does not consume more budget or create work.
            replay = client.post(f"/jobs/{source_id}/retry", json=request)
            assert replay.status_code == 202, replay.text
            assert replay.json()["job_id"] == identifier
            assert replay.json()["idempotent_replay"] is True
            assert manager._orders.get_run(root_id) == root
            assert manager._futures == {}
            source_id = identifier
        assert 0 < charges[0] < charges[1] < 90
