"""Public recovery observations must not promise more than their evidence."""

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service import gnn_candidate_stages
from dsnnml.service.app import create_app
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service import test_gnn_candidate_api as candidates
from tests.service.test_gnn_designed_chain import request as designed_request
from tests.service.test_gnn_snapshot_api import inline_runner, request
from tests.service.test_service_e2e import _wait_terminal


def settle(client, job):
    result = _wait_terminal(client, job)
    future = client.app.state.manager._futures.get(job)
    if future:
        future.result(timeout=10)
    return result


@pytest.mark.parametrize("family", ["preset", "physics", "sage", "gat"])
def test_candidate_retry_when_frozen_pod_stage_failed(tmp_path, monkeypatch, family):
    if family in {"sage", "gat"}:
        monkeypatch.setattr(candidates, "request", lambda root, **kwargs:
                            designed_request(root, **dict(kwargs, aggregator=family)))
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        parent = candidates.parent_job(client, tmp_path, pinn=family == "physics")
        assert settle(client, parent)["status"] == "succeeded"
        before = candidates.hashes(jobs / parent)
        value = candidates.body(tmp_path, assessment=True)
        value["gnn_checkpoint_interval_batches"] = 1

        def fail(context):
            raise OSError("test frozen parent POD stage unavailable")

        with monkeypatch.context() as patch:
            patch.setattr(gnn_candidate_stages, "execute_candidate_pod", fail)
            response = client.post(f"/jobs/{parent}/candidates", json=value)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = settle(client, source)
        assert failed["status"] == "failed" and "POD stage unavailable" in failed["error"]
        report = client.get(f"/jobs/{source}/checkpoint-validation")
        assert report.status_code == 200, report.text
        node = next(n for n in report.json()["nodes"] if n["component"] == "GNNTopologyModel")
        assert node["status"] == "not_checked" and node["reason"] == "stage_identity_unavailable"
        response = client.post(f"/jobs/{source}/retry", json={})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = settle(client, target)
        assert result["status"] == "succeeded", result.get("error")
        assert result["summary"]["resumed_from_epoch"] == 0
        assert result["summary"]["resumed_from_batch"] == 0
        assert result["summary"]["incremental"]["parent_job_id"] == parent
        assert client.get(f"/jobs/{target}/model").status_code == 200
        assert candidates.hashes(jobs / parent) == before


@pytest.mark.parametrize("corrupt", [False, True])
def test_ordinary_checkpoint_preview_checks_files_without_loading_state(tmp_path, monkeypatch, corrupt):
    jobs = tmp_path / "jobs"
    value = request(tmp_path)
    value["initialization_policy"] = "fresh"
    original = RunCheckpointStore.save

    def fail(self, payload, **kwargs):
        original(self, payload, **kwargs)
        if "ordinary_state" in payload:
            raise OSError("test saved ordinary state")

    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", fail)
            response = client.post("/production-orders", json=value)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = settle(client, source)
        assert failed["status"] == "failed" and "saved ordinary state" in failed["error"]
        if corrupt:
            path = next((jobs / source / "checkpoints/in_progress").glob("*.pt"))
            path.write_bytes(b"test damaged temporary checkpoint")
        before = candidates.hashes(jobs / source)

        def forbidden(*args, **kwargs):
            raise AssertionError("preview must never load Torch payloads")

        with monkeypatch.context() as patch:
            patch.setattr(torch, "load", forbidden)
            response = client.get(f"/jobs/{source}/checkpoint-validation")
        assert response.status_code == 200, response.text
        report = response.json()
        node = next(n for n in report["nodes"] if n["component"] == "GNNTopologyModel")
        assert node["status"] == ("rejected" if corrupt else "files_verified")
        assert report["checkpoint_eligibility"] == "not_fully_evaluated"
        assert "checkpoint_payload" in report["pending_checks"]
        assert "actual_recovery" in report["pending_checks"]
        assert candidates.hashes(jobs / source) == before
