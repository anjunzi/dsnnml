"""Joint HTTP training preserves progress when maintenance access is refused."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_joint_temporal import request, source


def test_joint_save_refuses_protection_after_payload_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="payload_close")


def test_joint_candidate_save_refuses_protection_after_payload_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="payload_close", candidate=True)


@pytest.mark.parametrize("candidate", [False, True])
@pytest.mark.parametrize("phase", ["payload_published", "manifest_close", "prune_scan", "normal"])
def test_joint_save_boundaries_and_normal_delivery(tmp_path, monkeypatch, candidate, phase):
    _execute(tmp_path, monkeypatch, phase=phase, candidate=candidate)


@pytest.mark.parametrize("candidate", [False, True])
@pytest.mark.parametrize("phase", ["payload_close", "normal"])
def test_joint_batch_save_protection_and_normal_delivery(tmp_path, monkeypatch, candidate, phase):
    _execute(tmp_path, monkeypatch, phase=phase, candidate=candidate, batch=True)


def _hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def _execute(tmp_path, monkeypatch, *, phase, candidate=False, batch=False):
    artifact = source(tmp_path)
    data = artifact.local_path()
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    body = request(artifact)
    body["initialization_policy"] = "fresh"
    body["data_bindings"]["joint.training_data"]["version"] = "synthetic-v1"
    jobs = tmp_path / "jobs"
    endpoint = "/production-orders"
    parent, parent_before, extra_data = None, None, {}
    if candidate:
        body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(endpoint, json=body)
            assert accepted.status_code == 202, accepted.text
            parent = accepted.json()["job_id"]
            done = wait_for_job(api, parent)
            assert done["status"] == "succeeded", done
        parent_before = _hashes(jobs / parent)
        with np.load(data) as arrays:
            times, fields = arrays["times"], arrays["snapshots"] + np.float32(.2)
        new_data = tmp_path / "candidate.npz"
        np.savez(new_data, times=times, snapshots=fields)
        ref = ArtifactRef.from_local_file("new", new_data, kind="dataset", format="npz", version="new-v1", metadata={
            "contract_id": "same-grid-temporal-v1", "dataset_version": "new-v1",
            "point_ids": ["a", "b", "c"], "field_variables": ["pressure"]})
        body = dict(artifact=ref.to_dict(), reason="protected joint candidate progress", epochs=2, batch_size=7, device="cpu")
        extra_data[new_data] = hashlib.sha256(new_data.read_bytes()).hexdigest()
        endpoint = f"/jobs/{parent}/candidates"
    if batch:
        if candidate:
            body["joint_checkpoint_interval_batches"] = 1
        else:
            body["recipe_snapshot"]["nodes"][0]["parameters"].update(checkpoint_interval_batches=1, batch_size=7)
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        for workspace in jobs.iterdir() if jobs.exists() else []:
            if not workspace.is_dir() or workspace.name == parent or not (workspace / "order.json").is_file():
                continue
            stages = [json.loads(p.read_text()) for p in (workspace / "stages").glob("*.json")]
            if not armed and any(s["component"] == "JointTemporalField" and s["status"] == "running" for s in stages):
                with (tmp_path / "checkpoint-save-fault.json").open("x") as stream:
                    json.dump(dict(workspace=str(workspace), phase=phase), stream)
                armed.append(workspace)
                with monkeypatch.context() as environment:
                    environment.setenv("DSNNML_TEST_CHECKPOINT_SAVE_ROOT", str(tmp_path))
                    environment.setenv("PYTHONPATH", str(Path(__file__).parent / "checkpoint_save_site")
                                       + os.pathsep + os.environ.get("PYTHONPATH", ""))
                    return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", start_process)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(endpoint, json=body)
            assert accepted.status_code == 202, accepted.text
            run = accepted.json()["job_id"]
            done = wait_for_job(api, run)
            assert armed == [jobs / run], done
            observed = json.loads((tmp_path / "checkpoint-save-observed.json").read_text())
            audit = tmp_path / "checkpoint-save-access.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            expected = [1, 2] if phase == "normal" else ([1] if phase == "prune_scan" else [])
            assert [e["epoch"] for e in api.get(f"/jobs/{run}/events").json() if e["event"] == "epoch"] == expected
            if phase == "normal":
                assert done["status"] == "succeeded", done
                assert done["summary"]["checkpoint_interval_batches"] == int(batch)
                assert done["summary"]["resumed_from_batch"] == 0
                assert api.get(f"/jobs/{run}/model").status_code == 200
            else:
                assert done["status"] == "failed" and "维护任务卷" in done["error"], done
                assert api.get(f"/jobs/{run}/model").status_code != 200
    if phase == "normal":
        if batch:
            assert all(not Path(p).exists() for p in observed["before"])
        else:
            manifest, = (jobs / run / "checkpoints/in_progress").glob("*-resume.json")
            metadata = json.loads(manifest.read_text())
            assert metadata["completed_epoch"] == 2
            payload, = (jobs / run / "checkpoints/in_progress").glob("*.pt")
            assert payload.name == metadata["checkpoint_file"]
            retained = {str(manifest), str(payload)}
            assert retained <= set(observed["before"])
            assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == observed["before"][p] for p in retained)
            assert all(not Path(p).exists() for p in set(observed["before"]) - retained)
    else:
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == value for p, value in observed["before"].items())
    if phase == "prune_scan":
        assert len([p for p in observed["before"] if p.endswith(".pt")]) == 2
    assert hashlib.sha256(data.read_bytes()).hexdigest() == digest
    if parent is not None:
        assert _hashes(jobs / parent) == parent_before
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == value for p, value in extra_data.items())
