"""HTTP cancellation and fail-closed source checks with bounded CPU fits."""

import json
from threading import Event

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service import test_gnn_candidate_api as candidates
from tests.service.test_cnn_api import _wait as _wait_terminal
from tests.service.test_gnn_candidate_api import body, hashes, parent_job
from tests.service.test_gnn_designed_chain import request as designed_request
from tests.service.test_gnn_snapshot_api import inline_runner


@pytest.mark.parametrize("family", ["preset", "physics", "sage", "gat"])
@pytest.mark.parametrize("mode", ["cancel", "corrupt"])
def test_candidate_batch_cancel_or_corrupt_source(tmp_path, monkeypatch, family, mode):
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
        ready, release = Event(), Event()
        original = RunCheckpointStore.save

        def interrupt(self, payload, **kwargs):
            result = original(self, payload, **kwargs)
            if "candidate_state" in payload and kwargs.get("completed_batches") == 1:
                if mode == "corrupt":
                    raise OSError("interrupt after first batch")
                ready.set()
                if not release.wait(20):
                    raise TimeoutError("test did not release checkpoint")
            return result

        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", interrupt)
            response = client.post(f"/jobs/{parent}/candidates", json=value)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            if mode == "cancel":
                try:
                    assert ready.wait(15)
                    canceled = client.post(f"/jobs/{source}/cancel", json={"reason": "test batch cancellation"})
                    assert canceled.status_code == 200, canceled.text
                finally:
                    release.set()
            result = _wait_terminal(client, source)
        assert result["status"] == ("canceled" if mode == "cancel" else "failed"), result
        assert client.get(f"/jobs/{source}/model").status_code == 409
        if mode == "cancel":
            stage = next(x for x in client.get(f"/jobs/{source}/stages").json() if x["component"] == "GNNTopologyModel")
            assert stage["cancel_safe_point"] == "gnn_candidate_train_batch_complete"
            assert client.post(f"/jobs/{source}/retry", json={}).status_code == 409
        else:
            progress = jobs / source / "checkpoints/in_progress"
            manifest = json.loads(next(progress.glob("*-resume.json")).read_text())
            (progress / manifest["checkpoint_file"]).write_bytes(b"invalid test checkpoint")
            before_source = hashes(jobs / source)
            monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("corrupt source triggered training"))
            response = client.post(f"/jobs/{source}/retry", json={})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            failed = _wait_terminal(client, target)
            assert failed["status"] == "failed", failed
            assert "checkpoint failed integrity validation" in failed["error"]
            assert client.get(f"/jobs/{target}/model").status_code == 409
            assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
            assert hashes(jobs / source) == before_source
        client.app.state.manager.shutdown(wait=True)
        assert hashes(jobs / parent) == before_parent


@pytest.mark.parametrize("pinn", [False, True])
def test_batch_assessment_failure_retry_of_retry_and_next_generation(tmp_path, monkeypatch, pinn):
    def batch_body(root, assessment=False):
        value = body(root, assessment=assessment)
        value["gnn_checkpoint_interval_batches"] = 1
        return value

    monkeypatch.setattr(candidates, "body", batch_body)
    candidates.test_assessment_failure_retry_of_retry_reuses_owned_stages(tmp_path, monkeypatch, pinn)
