"""Repeated final-epoch delivery failure and reopened CPU service recovery."""

import json

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service import gnn_snapshot
from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait
from tests.service.test_gnn_candidate_api import hashes
from tests.service.test_gnn_designed_chain import request as designed_request
from tests.service.test_gnn_snapshot_api import inline_runner, request


@pytest.mark.parametrize("family", ["preset", "physics", "sage", "gat"])
def test_final_epoch_retry_of_retry_after_service_reopen(tmp_path, monkeypatch, family):
    value = (designed_request if family in {"sage", "gat"} else request)(
        tmp_path, pinn=family == "physics", aggregator=family if family in {"sage", "gat"} else "sage")
    value["initialization_policy"] = "fresh"
    jobs, sources = tmp_path / "jobs", []

    def fail(*args, **kwargs):
        raise OSError("test ordinary native delivery failure")

    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        with monkeypatch.context() as patch:
            patch.setattr(gnn_snapshot, "save_gnn_snapshot", fail)
            for attempt in range(2):
                response = client.post("/production-orders" if not sources else f"/jobs/{sources[-1]}/retry",
                                       json=value if not sources else {})
                assert response.status_code == 202, response.text
                source = response.json()["job_id"]
                failed = _wait(client, source)
                assert failed["status"] == "failed" and "ordinary native delivery failure" in failed["error"]
                progress = jobs / source / "checkpoints/in_progress"
                manifest = json.loads(next(progress.glob("*-resume.json")).read_text())
                assert manifest["completed_epoch"] == 2
                payload = torch.load(progress / manifest["checkpoint_file"], map_location="cpu", weights_only=True)["ordinary_state"]
                assert payload["completed_epoch"] == 2
                if attempt:
                    assert not [e for e in client.get(f"/jobs/{source}/events").json() if e["event"] == "epoch"]
                assert client.get(f"/jobs/{source}/model").status_code == 409
                sources.append(source)
        before = {source: hashes(jobs / source / "checkpoints/in_progress") for source in sources}
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post(f"/jobs/{sources[-1]}/retry", json={})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = _wait(client, target)
        assert result["status"] == "succeeded", result.get("error")
        future = client.app.state.manager._futures.get(target)
        if future:
            future.result(timeout=10)
        assert result["summary"]["resumed_from_epoch"] == 2
        assert result["summary"]["resume_source_job_id"] == sources[-1]
        actual = torch.load(jobs / target / "gnn/gnn_field.pt", map_location="cpu", weights_only=True)
        assert all(torch.equal(v, actual["state_dict"][k]) for k, v in payload["best_state_dict"].items())
        assert not [e for e in client.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
        assert client.get(f"/jobs/{target}/model").status_code == 200
        assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
        assert before == {source: hashes(jobs / source / "checkpoints/in_progress") for source in sources}
