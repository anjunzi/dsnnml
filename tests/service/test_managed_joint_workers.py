"""Actual Joint spawned workers must refuse protected parent bytes before training."""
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
from tests.service.test_joint_temporal import source
from tests.service.test_managed_joint_progress import joint_request


@pytest.mark.parametrize("role", ["root", "native", "stages", "onnx"])
def test_joint_worker_refuses_parent_protected_after_admission(tmp_path, monkeypatch, role):
    _refuses_source(tmp_path, monkeypatch, role)


def test_joint_worker_refuses_new_data_protected_after_admission(tmp_path, monkeypatch):
    _refuses_source(tmp_path, monkeypatch, "data")


@pytest.mark.parametrize("role", ["native", "data"])
def test_joint_worker_rechecks_source_after_file_closes(tmp_path, monkeypatch, role):
    _refuses_source(tmp_path, monkeypatch, "late_" + role)


def _refuses_source(tmp_path, monkeypatch, role):
    late = role.startswith("late_")
    if late:
        role = role[5:]
    artifact = source(tmp_path)
    with np.load(artifact.local_path()) as arrays:
        times, fields = arrays["times"], arrays["snapshots"] + np.float32(.2)
    path = tmp_path / "new-data/new.npz"
    path.parent.mkdir()
    np.savez(path, times=times, snapshots=fields)
    metadata = {**artifact.metadata, "contract_id": "same-grid-temporal-v1", "dataset_version": "new-v1",
                "point_ids": ["a", "b", "c"], "field_variables": ["pressure"]}
    changed = ArtifactRef.from_local_file("new", path, kind="dataset", format="npz", metadata=metadata).to_dict()
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        accepted = api.post("/production-orders", json=joint_request(artifact))
        assert accepted.status_code == 202, accepted.text
        parent = accepted.json()["job_id"]
        done = wait_for_job(api, parent)
        assert done["status"] == "succeeded", done
    root = jobs / parent
    native, = root.rglob("joint.pt")
    stage, = (root / "stages").glob("*.json")
    trigger = {"root": root / "status.json", "native": native, "stages": stage,
               "onnx": root / "onnx/blackbox_step.onnx", "data": path}[role]
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
    original[path] = hashlib.sha256(path.read_bytes()).hexdigest()
    start, faults = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        if not faults:
            with (tmp_path / "candidate-read-fault.json").open("x") as stream:
                json.dump(dict(mode="read_close" if late else "audit_read", jobs=str(jobs), target=str(trigger.parent),
                               parent=parent, trigger=str(trigger)), stream)
            if not late:
                with (trigger.parent / ".maintainer-store.json").open("x") as stream:
                    stream.write('{"contract":"unverifiable-synthetic-storage"}')
            faults.append(1)
        return start(process, *args, **kwargs)

    fixture = Path(__file__).parent / "candidate_read_site"
    with monkeypatch.context() as boundary:
        boundary.setenv("DSNNML_TEST_CANDIDATE_READ_ROOT", str(tmp_path))
        boundary.setenv("PYTHONPATH", str(fixture) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        boundary.setattr(BaseProcess, "start", start_process)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(f"/jobs/{parent}/candidates", json=dict(
                artifact=changed, reason="protected actual Joint worker", epochs=1, batch_size=7, device="cpu"))
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            done = wait_for_job(api, child)
            assert faults == [1] and done["status"] == "failed", done
            audit = tmp_path / "protected-file-opens.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            assert "维护任务卷" in done["error"], done
            assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
            assert api.get(f"/jobs/{child}/model").status_code != 200
            assert len(api.get("/jobs").json()["jobs"]) == 2
    if late:
        assert json.loads((tmp_path / "candidate-read-fault-observed.json").read_text()) == {
            "event": "read_close", "file": str(trigger)}
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
