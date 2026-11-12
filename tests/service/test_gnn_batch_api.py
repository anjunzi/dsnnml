"""Minimal CPU HTTP batch retry, reopening the service (not a host crash)."""

import json

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_gnn_candidate_api import body, hashes, parent_job
from tests.service.test_gnn_snapshot_api import inline_runner
from tests.service.test_service_e2e import _wait_terminal


@pytest.mark.parametrize("pinn", [False, True])
def test_candidate_batch_retry_after_service_reopen(tmp_path, monkeypatch, pinn):
    jobs = tmp_path / "jobs"
    value = body(tmp_path, assessment=True)
    value["gnn_checkpoint_interval_batches"] = 1
    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        parent = parent_job(client, tmp_path, pinn=pinn)
        future = client.app.state.manager._futures.get(parent)
        if future:
            future.result(timeout=10)
        parent_before = hashes(jobs / parent)
        preview = client.post(f"/jobs/{parent}/candidates/validate", json=value)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        original = RunCheckpointStore.save

        def fail(self, payload, **kwargs):
            original(self, payload, **kwargs)
            if "candidate_state" in payload and kwargs.get("completed_batches") == 1:
                raise OSError("committed candidate first batch")

        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", fail)
            response = client.post(f"/jobs/{parent}/candidates", json=value)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = _wait_terminal(client, source)
            assert failed["status"] == "failed" and "committed candidate" in failed["error"]
        source_before = hashes(jobs / source / "checkpoints/in_progress")
        manifest = next((jobs / source / "checkpoints/in_progress").glob("*-resume.json"))
        pointer = json.loads(manifest.read_text())
        assert pointer["completed_epoch"] == 0 and pointer["completed_batches"] == 1
    with TestClient(create_app(jobs_dir=jobs)) as client:
        direct = client.post(f"/jobs/{parent}/candidates", json=value)
        assert direct.status_code == 202, direct.text
        fresh = direct.json()["job_id"]
        fresh_result = _wait_terminal(client, fresh)
        assert fresh_result["status"] == "succeeded", fresh_result.get("error")
        response = client.post(f"/jobs/{source}/retry", json={})
        assert response.status_code == 202, response.text
        retry = response.json()["job_id"]
        result = _wait_terminal(client, retry)
        assert result["status"] == "succeeded", result.get("error")
        future = client.app.state.manager._futures.get(retry)
        if future:
            future.result(timeout=10)
        for target in (result["summary"], client.get(f"/jobs/{retry}/card").json()["training"]):
            assert target["resumed_from_epoch"] == 0 and target["resumed_from_batch"] == 1
            assert target["resume_status"] == "restored" and target["resume_source_job_id"] == source
        expected = torch.load(jobs / fresh / "gnn/gnn_field.pt", map_location="cpu", weights_only=True)
        actual = torch.load(jobs / retry / "gnn/gnn_field.pt", map_location="cpu", weights_only=True)
        assert all(torch.equal(v, actual["state_dict"][k]) for k, v in expected["state_dict"].items())
        assert result["summary"]["candidate_assessment"]["datasets"] == fresh_result["summary"]["candidate_assessment"]["datasets"]
        assert client.get(f"/jobs/{retry}/model").status_code == 200
        assert not list((jobs / retry / "checkpoints/in_progress").glob("*-resume.json"))
        assert hashes(jobs / source / "checkpoints/in_progress") == source_before
        assert hashes(jobs / parent) == parent_before


@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_designed_candidate_batch_retry(tmp_path, monkeypatch, aggregator):
    from tests.service import test_gnn_candidate_api as candidates
    from tests.service.test_gnn_designed_chain import request

    monkeypatch.setattr(candidates, "request", lambda root, **kwargs: request(root, **dict(kwargs, aggregator=aggregator)))
    test_candidate_batch_retry_after_service_reopen(tmp_path, monkeypatch, False)
