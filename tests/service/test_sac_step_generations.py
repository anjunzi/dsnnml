"""Step-trained candidate parents, inherited intervals and explicit episode mode."""

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_cnn_temporal_source import files
from tests.service.test_sac_step_reopen import inline, submission, terminal


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("interval", [None, 0])
def test_step_candidate_second_generation(tmp_path, monkeypatch, family, interval):
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        url, value, root = submission(client, tmp_path, family, True)
        root_before = files(jobs / root)
        response = client.post(url, json=value)
        assert response.status_code == 202, response.text
        parent = response.json()["job_id"]
        first = terminal(client, parent)
        assert first["status"] == "succeeded", first
        assert first["summary"]["checkpoint_interval_steps"] == 1
        parent_before = files(jobs / parent)
        with np.load(tmp_path / "candidate.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        for key in arrays:
            if key.endswith("initial_states"):
                arrays[key] *= .7
        path = tmp_path / "second.npz"
        np.savez(path, **arrays)
        value["environment"] = ArtifactRef.from_local_file("second", path, kind="dataset", format="npz",
            metadata=value["environment"]["metadata"]).to_dict()
        value["parameters"]["checkpoint_interval_steps"] = interval
        value["idempotency_key"] = "second"
        original = RunCheckpointStore.save

        def interrupt(store, payload, **kwargs):
            result = original(store, payload, **kwargs)
            if (kwargs.get("completed_batches") == 1 if interval is None else kwargs["completed_epoch"] == 1):
                raise OSError("test second generation saved")
            return result

        with monkeypatch.context() as patch:
            patch.setattr(NodeProcessExecutor, "execute", inline)
            patch.setattr(RunCheckpointStore, "save", interrupt)
            response = client.post(f"/jobs/{parent}/sac-candidates", json=value)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = terminal(client, source)
            assert failed["status"] == "failed" and "second generation saved" in failed["error"], failed
        source_before = files(jobs / source)
        response = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "second-retry"})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        done = terminal(client, target)
        assert done["status"] == "succeeded", done
        summary = done["summary"]
        assert summary["recovery_granularity"] == ("completed_step" if interval is None else "completed_episode")
        assert summary["resumed_from_episode"] == (0 if interval is None else 1)
        if interval is None:
            assert summary["resumed_from_step"] == 1
        assert summary["resume_source_job_id"] == source
        assert summary["paired_assessment"]["parent_job_id"] == parent
        manager = client.app.state.manager
        order = manager.require_order_snapshot(target)
        params = order["recipe_snapshot"]["nodes"][0]["parameters"]
        assert params["checkpoint_interval_steps"] == (1 if interval is None else 0)
        assert params["incremental"]["parent_job_id"] == parent
        assert summary["candidate_initialization"]["parent_training_id"] == manager.require_order_snapshot(parent)["order_id"]
        assert client.get(f"/jobs/{target}/model").status_code == 200
        assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
        assert files(jobs / root) == root_before and files(jobs / parent) == parent_before
        assert files(jobs / source) == source_before
