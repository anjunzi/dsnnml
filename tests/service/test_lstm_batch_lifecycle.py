"""Ordinary/candidate batch cancellation and invalid progress, minimal CPU only."""

import json
import os
from pathlib import Path
from threading import Event

import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from tests.service.test_cnn_api import _wait
from tests.service.test_lstm_candidate_api import _body, _hashes
from tests.service.test_lstm_designed_chain import request as designed_request
from tests.service.test_lstm_pinn_candidate_api import body as physics_body
from tests.service.test_lstm_pinn_candidate_api import request as physics_request
from tests.service.test_lstm_snapshot_api import _request, _submit


@pytest.mark.parametrize("family", ["preset", "designed", "physics"])
@pytest.mark.parametrize("candidate", [False, True])
@pytest.mark.parametrize("mode", ["cancel", "corrupt"])
def test_batch_lifecycle_refuses_invalid_continuation(tmp_path, monkeypatch, family, candidate, mode):
    body = {"preset": _request, "designed": designed_request, "physics": physics_request}[family](tmp_path)
    body["device"] = "cpu"
    network = next(node for node in body["recipe_snapshot"]["nodes"] if node["component"] == "LSTMBlackbox")
    network["parameters"]["checkpoint_interval_batches"] = 1
    jobs = tmp_path / "jobs"
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    with TestClient(create_app(jobs_dir=jobs, runner=runner)) as client:
        endpoint = "/production-orders"
        parent = None
        if candidate:
            parent, _ = _submit(client, body)
            with client.app.state.manager._lock:
                future = client.app.state.manager._futures.get(parent)
            if future is not None:
                future.result(timeout=10)
            parent_files = _hashes(jobs / parent)
            body = (physics_body if family == "physics" else _body)(tmp_path)
            body.pop("assessment")
            endpoint = f"/jobs/{parent}/candidates"
        ready, release = Event(), Event()
        real_replace = os.replace

        def interrupt(source, destination, *args, **kwargs):
            result = real_replace(source, destination, *args, **kwargs)
            target = Path(destination)
            if target.parent.name == "in_progress" and target.name.endswith("-resume.json"):
                manifest = json.loads(target.read_text(encoding="utf-8"))
                if manifest["completed_epoch"] == 0 and manifest.get("completed_batches") == 1:
                    if mode == "corrupt":
                        raise OSError("test interruption after batch commit")
                    ready.set()
                    if not release.wait(20):
                        raise TimeoutError("test checkpoint was not released")
            return result

        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", interrupt)
            response = client.post(endpoint, json=body)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            if mode == "cancel":
                try:
                    assert ready.wait(15)
                    canceled = client.post(f"/jobs/{source}/cancel", json={"reason": "batch lifecycle test"})
                    assert canceled.status_code == 200, canceled.text
                finally:
                    release.set()
            result = _wait(client, source)
        assert result["status"] == ("canceled" if mode == "cancel" else "failed"), result
        assert client.get(f"/jobs/{source}/model").status_code == 409
        if mode == "cancel":
            stages = client.get(f"/jobs/{source}/stages").json()
            stage = next(item for item in stages if item["component"] == "LSTMBlackbox")
            assert stage["cancel_safe_point"] == "trainer_batch_complete"
            assert client.post(f"/jobs/{source}/retry", json={}).status_code == 409
        else:
            root = jobs / source / "checkpoints" / "in_progress"
            manifest = json.loads(next(root.glob("*-resume.json")).read_text(encoding="utf-8"))
            (root / manifest["checkpoint_file"]).write_bytes(b"corrupt-test-progress")
            before = _hashes(jobs / source)

            def forbidden(*args, **kwargs):
                pytest.fail("invalid progress must not execute AdamW.step")

            monkeypatch.setattr(torch.optim.AdamW, "step", forbidden)
            response = client.post(f"/jobs/{source}/retry", json={})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            failed = _wait(client, target)
            assert failed["status"] == "failed", failed
            assert "required resume rejected" in failed["error"]
            assert client.get(f"/jobs/{target}/model").status_code == 409
            assert not list((jobs / target / "checkpoints" / "in_progress").glob("*-resume.json"))
            assert _hashes(jobs / source) == before
        client.app.state.manager.shutdown(wait=True)
        if parent is not None:
            assert _hashes(jobs / parent) == parent_files
