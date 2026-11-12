"""An upstream failure before LSTM execution is not lost training progress."""

import json

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service import test_temporal_candidate_api as base
from tests.service.test_temporal_batch_lifecycle import submission
from tests.service.test_temporal_candidate_batch_api import settled


@pytest.mark.parametrize("candidate", [False, True])
@pytest.mark.parametrize("derived", [False, True])
@pytest.mark.parametrize("evidence", ["valid", "missing_stage", "wrong_graph", "unexpected_progress"])
def test_upstream_failure_can_retry_without_training_checkpoint(tmp_path, monkeypatch, candidate, derived, evidence):
    import dsnnml.service.temporal_candidate_stages as candidates
    import dsnnml.training.temporal_field_artifact as ordinary

    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=base.inline_runner())) as client:
        url, value, parent = submission(client, tmp_path, candidate, derived, monkeypatch)
        if not candidate:
            value["initialization_policy"] = "fresh"
        parent_before = base.hashes(jobs / parent) if parent else None

        def fail(*args, **kwargs):
            raise OSError("test upstream POD failure before LSTM")

        with monkeypatch.context() as patch:
            patch.setattr(candidates if candidate else ordinary,
                          "_result" if candidate else "save_temporal_projection", fail)
            response = client.post(url, json=value)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = settled(client, source)
        assert failed["status"] == "failed" and "upstream POD failure" in failed["error"], failed
        stages = client.get(f"/jobs/{source}/stages").json()
        assert any(s["component"] == "PODReducer" and s["status"] == "failed" for s in stages)
        assert not any(s["component"] == "LSTMBlackbox" for s in stages)
        root = jobs / source
        if evidence == "missing_stage":
            # Only this test's synthetic failure evidence is removed.
            next((root / "stages").glob("*.json")).unlink()
        elif evidence == "wrong_graph":
            path = next((root / "stages").glob("*.json"))
            manifest = json.loads(path.read_text())
            manifest["execution_envelope"]["graph_id"] = "unrelated-graph"
            path.write_text(json.dumps(manifest))
        elif evidence == "unexpected_progress":
            progress = root / "checkpoints/in_progress"
            progress.mkdir(parents=True, exist_ok=True)
            (progress / "unrecognized-progress.txt").write_text("unproved progress")
        if evidence != "valid":
            monkeypatch.setattr(torch.optim.Adam, "step",
                                lambda *a, **k: pytest.fail("unproved pretraining failure must not train"))
        before = base.hashes(jobs / source)
        response = client.post(f"/jobs/{source}/retry", json={})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        actual = settled(client, target)
        if evidence != "valid":
            assert actual["status"] == "failed" and "integrity" in actual["error"], actual
            assert client.get(f"/jobs/{target}/model").status_code == 409
            assert not [row for row in client.get(f"/jobs/{target}/events").json() if row["event"] == "epoch"]
            assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
            assert base.hashes(jobs / source) == before
            if parent:
                assert base.hashes(jobs / parent) == parent_before
            return
        assert actual["status"] == "succeeded", actual.get("error")
        assert actual["summary"]["resumed_from_epoch"] == 0
        assert actual["summary"]["resumed_from_batch"] == 0
        assert actual["summary"]["resume_source_job_id"] == ""
        assert client.get(f"/jobs/{target}/model").status_code == 200
        assert base.hashes(jobs / source) == before
        if parent:
            assert base.hashes(jobs / parent) == parent_before
