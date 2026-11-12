"""Ordinary GNN complete-epoch cancellation and invalid-source HTTP gates."""

import json
from threading import Event

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_cnn_api import _wait
from tests.service.test_gnn_candidate_api import hashes
from tests.service.test_gnn_designed_chain import request as designed_request
from tests.service.test_gnn_snapshot_api import inline_runner, request


@pytest.mark.parametrize("family", ["preset", "physics", "sage", "gat"])
@pytest.mark.parametrize("mode", ["cancel", "corrupt", "missing"])
def test_epoch_lifecycle_rejects_invalid_continuation(tmp_path, monkeypatch, family, mode):
    value = (designed_request if family in {"sage", "gat"} else request)(
        tmp_path, pinn=family == "physics", aggregator=family if family in {"sage", "gat"} else "sage")
    value["initialization_policy"] = "fresh"
    jobs = tmp_path / "jobs"
    ready, release = Event(), Event()
    original = RunCheckpointStore.save

    def interrupt(self, payload, **kwargs):
        result = original(self, payload, **kwargs)
        if "ordinary_state" in payload and kwargs["completed_epoch"] == 1:
            if mode != "cancel":
                raise OSError("test interruption after epoch commit")
            ready.set()
            if not release.wait(20):
                raise TimeoutError("test epoch was not released")
        return result

    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", interrupt)
            response = client.post("/production-orders", json=value)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            if mode == "cancel":
                try:
                    assert ready.wait(15)
                    response = client.post(f"/jobs/{source}/cancel", json={"reason": "epoch test"})
                    assert response.status_code == 200, response.text
                finally:
                    release.set()
            result = _wait(client, source)
        assert result["status"] == ("canceled" if mode == "cancel" else "failed"), result
        assert client.get(f"/jobs/{source}/model").status_code == 409
        if mode == "cancel":
            stage = next(s for s in client.get(f"/jobs/{source}/stages").json() if s["component"] == "GNNTopologyModel")
            assert stage["cancel_safe_point"] == "gnn_epoch_start"
            assert client.post(f"/jobs/{source}/retry", json={}).status_code == 409
        else:
            progress = jobs / source / "checkpoints/in_progress"
            manifest_path = next(progress.glob("*-resume.json"))
            manifest = json.loads(manifest_path.read_text())
            if mode == "corrupt":
                (progress / manifest["checkpoint_file"]).write_bytes(b"test-corrupt-checkpoint")
            else:
                manifest_path.rename(manifest_path.with_suffix(".test-hidden"))
            before = hashes(jobs / source)
            monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("invalid epoch triggered training"))
            response = client.post(f"/jobs/{source}/retry", json={})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            failed = _wait(client, target)
            assert failed["status"] == "failed" and "ordinary GNN required resume rejected" in failed["error"], failed
            assert client.get(f"/jobs/{target}/model").status_code == 409
            assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
            assert hashes(jobs / source) == before
