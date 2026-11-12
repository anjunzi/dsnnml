"""Ordinary full-batch CPU recovery preserves existing forward/update rules."""

import copy

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_gnn_candidate_api import hashes
from tests.service.test_gnn_designed_chain import request as designed_request
from tests.service.test_gnn_snapshot_api import inline_runner, request
from tests.service.test_service_e2e import _wait_terminal


@pytest.mark.parametrize("family", ["preset", "physics", "sage", "gat"])
def test_complete_epoch_dropout_matches_continuous_training(tmp_path, monkeypatch, family):
    value = (designed_request if family in {"sage", "gat"} else request)(
        tmp_path, pinn=family == "physics", aggregator=family if family in {"sage", "gat"} else "sage")
    if family in {"preset", "physics"}:
        next(n for n in value["recipe_snapshot"]["nodes"] if n["component"] == "GNNTopologyModel")["parameters"]["dropout"] = .2
    jobs = tmp_path / "jobs"
    value["initialization_policy"] = "fresh"
    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        def submit():
            torch.manual_seed(17)
            response = client.post("/production-orders", json=copy.deepcopy(value))
            assert response.status_code == 202, response.text
            job = response.json()["job_id"]
            result = _wait_terminal(client, job)
            future = client.app.state.manager._futures.get(job)
            if future:
                future.result(timeout=10)
            return job, result

        baseline, expected = submit()
        assert expected["status"] == "succeeded", expected.get("error")
        original = RunCheckpointStore.save

        def fail(self, payload, **kwargs):
            result = original(self, payload, **kwargs)
            if "ordinary_state" in payload and kwargs["completed_epoch"] == 1:
                raise OSError("test completed full epoch")
            return result

        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", fail)
            source, failed = submit()
        assert failed["status"] == "failed" and "completed full epoch" in failed["error"]
        before = hashes(jobs / source / "checkpoints/in_progress")
        response = client.post(f"/jobs/{source}/retry", json={})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        actual = _wait_terminal(client, target)
        assert actual["status"] == "succeeded", actual.get("error")
        future = client.app.state.manager._futures.get(target)
        if future:
            future.result(timeout=10)
        assert actual["summary"]["resumed_from_epoch"] == 1
        left = torch.load(jobs / baseline / "checkpoints/network-gnn.pt", map_location="cpu", weights_only=True)
        right = torch.load(jobs / target / "checkpoints/network-gnn.pt", map_location="cpu", weights_only=True)
        assert left["history"] == right["history"]
        assert all(torch.equal(v, right["state_dict"][k]) for k, v in left["state_dict"].items())
        assert before == hashes(jobs / source / "checkpoints/in_progress")
        assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
