"""Complete-step cancellation and invalid-source rejection over real HTTP."""

import json
from threading import Event

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_cnn_temporal_source import files
from tests.service.test_sac_step_reopen import inline, submission, terminal


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("candidate", [False, True])
@pytest.mark.parametrize("mode", ["cancel", "corrupt", "missing"])
def test_step_lifecycle(tmp_path, monkeypatch, family, candidate, mode):
    jobs = tmp_path / "jobs"
    ready, release = Event(), Event()
    original = RunCheckpointStore.save

    def interrupt(self, payload, **kwargs):
        result = original(self, payload, **kwargs)
        if kwargs.get("completed_batches") == 1:
            if mode != "cancel":
                raise OSError("test SAC first step committed")
            ready.set()
            if not release.wait(20):
                raise TimeoutError("test cancel not released")
        return result

    with TestClient(create_app(jobs_dir=jobs)) as client:
        manager = client.app.state.manager
        url, value, parent = submission(client, tmp_path, family, candidate)
        parent_before = files(jobs / parent) if parent else None
        monkeypatch.setattr(NodeProcessExecutor, "execute", inline)
        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", interrupt)
            response = client.post(url, json=value)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            if mode == "cancel":
                try:
                    assert ready.wait(15)
                    response = client.post(f"/jobs/{source}/cancel", json={"reason": "SAC step cancel"})
                    assert response.status_code == 200, response.text
                finally:
                    release.set()
            failed = terminal(client, source)
        assert failed["status"] == ("canceled" if mode == "cancel" else "failed"), failed
        assert client.get(f"/jobs/{source}/model").status_code == 409
        if mode == "cancel":
            stages = client.get(f"/jobs/{source}/stages").json()
            assert any(stage.get("cancel_safe_point") == "sac_train_step_complete" for stage in stages), stages
            assert client.post(f"/jobs/{source}/retry", json={"idempotency_key": "cancel-retry"}).status_code == 409
        else:
            progress = jobs / source / "checkpoints/in_progress"
            manifest_path, = progress.glob("*-resume.json")
            if mode == "corrupt":
                manifest = json.loads(manifest_path.read_text())
                (progress / manifest["checkpoint_file"]).write_bytes(b"test damaged SAC checkpoint")
            else:
                manifest_path.rename(manifest_path.with_suffix(".test-hidden"))
            before = files(jobs / source)
            # Validation must reject before any optimizer changes, even inline.
            import torch

            monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("bad source must not train"))
            count = len(manager._orders.list_runs())
            response = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "invalid-source"})
            if candidate:
                assert response.status_code == 409, response.text
                assert len(manager._orders.list_runs()) == count
            else:
                assert response.status_code == 202, response.text
                target = response.json()["job_id"]
                actual = terminal(client, target)
                assert actual["status"] == "failed", actual
                assert client.get(f"/jobs/{target}/model").status_code == 409
                assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
            assert files(jobs / source) == before
        if parent:
            assert files(jobs / parent) == parent_before
