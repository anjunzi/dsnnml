"""Joint batch-mode final progress survives consecutive delivery failures."""

import json

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_joint_batch_reopen import inline_runner, submission
from tests.service.test_joint_candidate_lifecycle import terminal
from tests.service.test_joint_parent import file_bytes


@pytest.mark.parametrize("candidate", [False, True])
def test_two_delivery_failures_then_reopen_without_new_epoch(tmp_path, monkeypatch, candidate):
    import dsnnml.service.joint_candidate_execution as candidates
    import dsnnml.training.temporal_field_artifact as ordinary

    jobs = tmp_path / "jobs"
    snapshots = {}
    def progress(job):
        root = jobs / job / "checkpoints/in_progress"
        manifest = json.loads(next(root.glob("*-resume.json")).read_text())
        payload = torch.load(root / manifest["checkpoint_file"], weights_only=True)
        return payload["joint_candidate_state"] if candidate else payload["joint_state"]["progress"]
    def fail(*a, **k):
        raise OSError("test Joint native delivery failed")
    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        manager = client.app.state.manager
        url, value, parent = submission(client, tmp_path, candidate)
        parent_before = file_bytes(jobs / parent) if parent else None
        with monkeypatch.context() as patch:
            patch.setattr(candidates if candidate else ordinary,
                          "save_joint_candidate" if candidate else "save_temporal_field", fail)
            for attempt in range(2):
                response = client.post(url, json=value)
                assert response.status_code == 202, response.text
                source = response.json()["job_id"]
                actual = terminal(manager, source)
                assert actual["status"] == "failed" and "native delivery failed" in actual["error"], actual
                assert client.get(f"/jobs/{source}/model").status_code == 409
                saved = progress(source)
                assert saved["completed_epoch"] == 2 and saved["completed_batches"] == 0
                assert saved["batch_progress"] is None and len(saved["history"]) == 2
                snapshots[source] = file_bytes(jobs / source / "checkpoints/in_progress")
                if attempt == 0:
                    expected = saved
                    patch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("delivery retry must not train"))
                else:
                    assert saved["history"] == expected["history"]
                    assert all(torch.equal(v, saved["best_state_dict"][k]) for k, v in expected["best_state_dict"].items())
                url, value = f"/jobs/{source}/retry", {}
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post(url, json=value)
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        actual = terminal(client.app.state.manager, target)
        assert actual["status"] == "succeeded", actual.get("error")
        for info in (actual["summary"], client.get(f"/jobs/{target}/card").json()["training"]):
            assert info["resumed_from_epoch"] == 2 and info["resumed_from_batch"] == 0
            assert info["resume_source_job_id"] == source
        stage, = client.get(f"/jobs/{target}/stages").json()
        final = torch.load(stage["artifacts"]["checkpoint"], weights_only=True)
        assert final["history"] == expected["history"]
        assert all(torch.equal(v, final["state_dict"][k]) for k, v in expected["best_state_dict"].items())
        assert client.get(f"/jobs/{target}/model").status_code == 200
        assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
        for job, before in snapshots.items():
            assert file_bytes(jobs / job / "checkpoints/in_progress") == before
        if parent:
            assert file_bytes(jobs / parent) == parent_before
