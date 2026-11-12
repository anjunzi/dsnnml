"""Terminal training state must survive repeated native-delivery failures."""

import json

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import gnn_candidate_stages
from dsnnml.service.app import create_app
from tests.service import test_gnn_candidate_api as candidates
from tests.service.test_gnn_candidate_api import body, hashes, parent_job
from tests.service.test_gnn_designed_chain import request as designed_request
from tests.service.test_gnn_snapshot_api import inline_runner
from tests.service.test_service_e2e import _wait_terminal


@pytest.mark.parametrize("family", ["preset", "physics", "sage", "gat"])
def test_final_epoch_is_owned_by_each_retry_before_delivery(tmp_path, monkeypatch, family):
    if family in {"sage", "gat"}:
        monkeypatch.setattr(candidates, "request", lambda root, **kwargs: designed_request(root, **dict(kwargs, aggregator=family)))
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        parent = parent_job(client, tmp_path, pinn=family == "physics")
        future = client.app.state.manager._futures.get(parent)
        if future:
            future.result(timeout=10)
        before_parent = hashes(jobs / parent)
        value = body(tmp_path)
        value["gnn_checkpoint_interval_batches"] = 1

        def fail(*args, **kwargs):
            raise OSError("test native delivery failure")

        sources = []
        with monkeypatch.context() as patch:
            patch.setattr(gnn_candidate_stages, "save_gnn_snapshot", fail)
            for attempt in range(2):
                response = client.post(f"/jobs/{parent}/candidates" if not sources else f"/jobs/{sources[-1]}/retry",
                                       json=value if not sources else {})
                assert response.status_code == 202, response.text
                job = response.json()["job_id"]
                result = _wait_terminal(client, job)
                assert result["status"] == "failed" and "native delivery failure" in result["error"]
                assert client.get(f"/jobs/{job}/model").status_code == 409
                pointer = json.loads(next((jobs / job / "checkpoints/in_progress").glob("*-resume.json")).read_text())
                assert pointer["completed_epoch"] == 2 and pointer["completed_batches"] == 0
                if attempt:
                    assert not [e for e in client.get(f"/jobs/{job}/events").json() if e["event"] == "epoch"]
                sources.append(job)
        before_sources = {job: hashes(jobs / job / "checkpoints/in_progress") for job in sources}
        response = client.post(f"/jobs/{sources[-1]}/retry", json={})
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        result = _wait_terminal(client, job)
        assert result["status"] == "succeeded", result.get("error")
        # Success is durable before the same worker performs owned cleanup.
        future = client.app.state.manager._futures.get(job)
        if future:
            future.result(timeout=10)
        assert result["summary"]["resumed_from_epoch"] == 2
        assert result["summary"]["resumed_from_batch"] == 0
        assert result["summary"]["resume_source_job_id"] == sources[-1]
        assert not [e for e in client.get(f"/jobs/{job}/events").json() if e["event"] == "epoch"]
        assert not list((jobs / job / "checkpoints/in_progress").glob("*-resume.json"))
        assert client.get(f"/jobs/{job}/model").status_code == 200
        assert before_sources == {source: hashes(jobs / source / "checkpoints/in_progress") for source in sources}
        assert hashes(jobs / parent) == before_parent
