"""Public CPU recovery across warmup, a sparse final step and safety stops."""

import json
from copy import deepcopy

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_cnn_temporal_source import files
from tests.service.test_sac_step_api import body
from tests.service.test_sac_step_reopen import inline, terminal


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("mode", ["warmup", "sparse_tail", "safety_stop"])
def test_public_step_boundaries(tmp_path, monkeypatch, family, mode):
    value, artifact = body(tmp_path, family)
    value["initialization_policy"] = "fresh"
    params = value["recipe_snapshot"]["nodes"][0]["parameters"]
    params["checkpoint_interval_steps"] = 3 if mode == "sparse_tail" else 1
    params["batch_size"] = 6 if mode == "warmup" else 1 if mode == "safety_stop" else 2
    if mode == "safety_stop":
        with np.load(tmp_path / "parent.npz", allow_pickle=False) as archive:
            arrays = {key: archive[key].copy() for key in archive.files}
        arrays["B"][:] = 100
        path = tmp_path / "safety.npz"
        np.savez(path, **arrays)
        binding = next(iter(value["data_bindings"]))
        value["data_bindings"][binding] = ArtifactRef.from_local_file("safety", path, kind="dataset", format="npz",
            metadata=artifact["metadata"]).to_dict()
    baseline = deepcopy(value)
    baseline["recipe_snapshot"]["nodes"][0]["parameters"]["checkpoint_interval_steps"] = 0
    original = RunCheckpointStore.save
    boundary = 4 if mode in {"warmup", "sparse_tail"} else 1

    def interrupt(store, payload, **kwargs):
        result = original(store, payload, **kwargs)
        if kwargs.get("completed_batches") == boundary:
            raise OSError("test SAC boundary saved")
        return result

    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/production-orders", json=baseline)
        assert response.status_code == 202, response.text
        direct = response.json()["job_id"]
        expected = terminal(client, direct)
        assert expected["status"] == "succeeded", expected
        with monkeypatch.context() as patch:
            patch.setattr(NodeProcessExecutor, "execute", inline)
            patch.setattr(RunCheckpointStore, "save", interrupt)
            response = client.post("/production-orders", json=value)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = terminal(client, source)
            assert failed["status"] == "failed" and "boundary saved" in failed["error"], failed
        progress = jobs / source / "checkpoints/in_progress"
        manifest = json.loads(next(progress.glob("*-resume.json")).read_text())
        saved = torch.load(progress / manifest["checkpoint_file"], weights_only=True)["sac_state"]
        assert saved["completed_episode"] == 0 and saved["completed_steps"] == boundary
        assert saved["history"] == [] and saved["best_state_dict"] is None
        if mode == "warmup":
            assert saved["updates"] == 0
        if mode == "safety_stop":
            assert saved["step_progress"]["terminal"]
        before = files(jobs / source)
        response = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "boundary"})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        actual = terminal(client, target)
        assert actual["status"] == "succeeded", actual
        for key in ("history", "updates", "best_episode", "test"):
            assert actual["summary"][key] == expected["summary"][key]
        assert actual["summary"]["resumed_from_episode"] == 0
        assert actual["summary"]["resumed_from_step"] == boundary
        left = torch.load(jobs / direct / "sac/policy.pt", weights_only=True)
        right = torch.load(jobs / target / "sac/policy.pt", weights_only=True)
        assert all(torch.equal(v, right["state_dict"][k]) for k, v in left["state_dict"].items())
        assert files(jobs / source) == before
        assert not list((jobs / target / "checkpoints/in_progress").glob("*-resume.json"))
