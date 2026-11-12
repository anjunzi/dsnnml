"""Public cancellation and fail-closed source handling for Joint batches."""

import json
from threading import Event

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_joint_batch_reopen import inline_runner, submission
from tests.service.test_joint_candidate_lifecycle import terminal
from tests.service.test_joint_parent import file_bytes


@pytest.mark.parametrize("candidate", [False, True])
@pytest.mark.parametrize("mode", ["cancel", "corrupt", "missing"])
def test_batch_lifecycle(tmp_path, monkeypatch, candidate, mode):
    jobs = tmp_path / "jobs"
    ready, release = Event(), Event()
    original = RunCheckpointStore.save
    def interrupt(self, payload, **kwargs):
        result = original(self, payload, **kwargs)
        if kwargs.get("completed_batches") == 1:
            if mode != "cancel":
                raise OSError("test Joint batch committed")
            ready.set()
            if not release.wait(20):
                raise TimeoutError("test cancel not released")
        return result
    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        manager = client.app.state.manager
        url, value, parent = submission(client, tmp_path, candidate)
        parent_before = file_bytes(jobs / parent) if parent else None
        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", interrupt)
            response = client.post(url, json=value)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            if mode == "cancel":
                try:
                    assert ready.wait(15)
                    response = client.post(f"/jobs/{source}/cancel", json={"reason": "Joint batch cancel"})
                    assert response.status_code == 200, response.text
                finally:
                    release.set()
            failed = terminal(manager, source)
        assert failed["status"] == ("canceled" if mode == "cancel" else "failed"), failed
        assert client.get(f"/jobs/{source}/model").status_code == 409
        if mode == "cancel":
            stage, = client.get(f"/jobs/{source}/stages").json()
            assert stage["cancel_safe_point"] == ("joint_candidate_train_batch_complete" if candidate
                                                  else "joint_train_batch_complete")
            assert client.post(f"/jobs/{source}/retry", json={}).status_code == 409
        else:
            progress = jobs / source / "checkpoints/in_progress"
            manifest_path, = progress.glob("*-resume.json")
            if mode == "corrupt":
                manifest = json.loads(manifest_path.read_text())
                (progress / manifest["checkpoint_file"]).write_bytes(b"test damaged Joint checkpoint")
            else:
                manifest_path.rename(manifest_path.with_suffix(".test-hidden"))
            before = file_bytes(jobs / source)
            monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("bad source must not train"))
            count = len(manager._orders.list_runs())
            response = client.post(f"/jobs/{source}/retry", json={})
            if candidate:
                assert response.status_code == 409, response.text
                assert response.json()["error"]["code"] == "JOINT_CANDIDATE_RETRY_INVALID"
                assert len(manager._orders.list_runs()) == count
            else:
                assert response.status_code == 202, response.text
                target = response.json()["job_id"]
                actual = terminal(manager, target)
                assert actual["status"] == "failed" and "integrity" in actual["error"], actual
                assert client.get(f"/jobs/{target}/model").status_code == 409
                assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
            assert file_bytes(jobs / source) == before
        if parent:
            assert file_bytes(jobs / parent) == parent_before
