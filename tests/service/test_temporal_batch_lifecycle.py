"""Public same-grid batch cancellation and invalid-source rejection."""

import hashlib
import json
from threading import Event

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service import test_temporal_candidate_api as base
from tests.service.test_cnn_api import _wait
from tests.service.test_temporal_candidate_batch_api import settled
from tests.service.test_temporal_design_plan import recipe as derived_recipe


def submission(client, root, candidate, derived, monkeypatch):
    if derived:
        monkeypatch.setattr(base, "recipe", derived_recipe)
    if candidate:
        parent = base.parent_job(client, root)
        assert settled(client, parent)["status"] == "succeeded"
        value = base.body(root, assessment=False)
        value["temporal_checkpoint_interval_batches"] = 1
        return f"/jobs/{parent}/candidates", value, parent
    graph = base.recipe()
    graph["nodes"][1]["parameters"].update(checkpoint_interval_batches=1, epochs=2)
    return "/production-orders", {"name": "temporal lifecycle", "recipe_snapshot": graph,
        "data_bindings": {"pod.snapshots": base.artifact(root, "ordinary", 0.)}, "device": "cpu"}, None


@pytest.mark.parametrize("candidate", [False, True])
@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize("mode", ["cancel", "corrupt", "missing", "resigned_moment", "resigned_cursor"])
def test_batch_http_lifecycle(tmp_path, monkeypatch, candidate, derived, mode):
    jobs = tmp_path / "jobs"
    ready, release = Event(), Event()
    original = RunCheckpointStore.save

    def interrupt(self, payload, **kwargs):
        value = original(self, payload, **kwargs)
        if kwargs.get("completed_batches") == 1:
            if mode != "cancel":
                raise OSError("test temporal batch committed")
            ready.set()
            if not release.wait(20):
                raise TimeoutError("test temporal cancellation not released")
        return value

    with TestClient(create_app(jobs_dir=jobs, runner=base.inline_runner())) as client:
        url, value, parent = submission(client, tmp_path, candidate, derived, monkeypatch)
        parent_before = base.hashes(jobs / parent) if parent else None
        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", interrupt)
            response = client.post(url, json=value)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            if mode == "cancel":
                try:
                    assert ready.wait(15)
                    response = client.post(f"/jobs/{source}/cancel", json={"reason": "batch lifecycle test"})
                    assert response.status_code == 200, response.text
                finally:
                    release.set()
            result = _wait(client, source)
        assert result["status"] == ("canceled" if mode == "cancel" else "failed"), result
        assert client.get(f"/jobs/{source}/model").status_code == 409
        if mode == "cancel":
            stage = next(s for s in client.get(f"/jobs/{source}/stages").json() if s["component"] == "LSTMBlackbox")
            assert stage["cancel_safe_point"] == ("temporal_candidate_train_batch_complete" if candidate
                                                  else "temporal_train_batch_complete")
            assert client.post(f"/jobs/{source}/retry", json={}).status_code == 409
        else:
            progress = jobs / source / "checkpoints/in_progress"
            path = next(progress.glob("*-resume.json"))
            if mode == "corrupt":
                manifest = json.loads(path.read_text())
                (progress / manifest["checkpoint_file"]).write_bytes(b"test damaged temporal checkpoint")
            elif mode == "missing":
                path.rename(path.with_suffix(".test-hidden"))
            else:
                # Recompute the file receipt: rejection must come from deep
                # state validation, not merely the outer checksum guard.
                manifest = json.loads(path.read_text())
                checkpoint = progress / manifest["checkpoint_file"]
                payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
                state = payload["candidate_state" if candidate else "ordinary_state"]
                if mode == "resigned_moment":
                    moments = state["optimizer_state_dict"]["state"]
                    next(iter(moments.values()))["exp_avg_sq"].fill_(-1)
                else:
                    assert state["batch_progress"]["cursor"] > 1
                    state["batch_progress"]["cursor"] = 1
                torch.save(payload, checkpoint)
                manifest.update(size_bytes=checkpoint.stat().st_size,
                                sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
                path.write_text(json.dumps(manifest))
                store = RunCheckpointStore(progress, component=manifest["component"],
                    node_id=manifest["node_id"], execution_fingerprint=manifest["execution_fingerprint"])
                restored, status = store.load(progress)
                assert restored is not None and status == "restored"
                monkeypatch.setattr(torch.optim.Adam, "load_state_dict",
                                    lambda *a, **k: pytest.fail("bad state must not be installed"))
            before = base.hashes(jobs / source)
            monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("bad source must not update Adam"))
            response = client.post(f"/jobs/{source}/retry", json={})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            failed = settled(client, target)
            expected = {"resigned_moment": "invalid temporal candidate Adam moment tensor",
                        "resigned_cursor": "completed batch cursor"}.get(mode, "integrity")
            assert failed["status"] == "failed" and expected in failed["error"], failed
            assert not [row for row in client.get(f"/jobs/{target}/events").json() if row["event"] == "epoch"]
            assert client.get(f"/jobs/{target}/model").status_code == 409
            assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
            assert base.hashes(jobs / source) == before
        if parent:
            assert base.hashes(jobs / parent) == parent_before
