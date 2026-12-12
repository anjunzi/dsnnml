"""Existing SAC previews refuse protected parents and proposed environments."""
import hashlib
import multiprocessing.connection
import subprocess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.test_sac_simulation import wait
from tests.service.test_sac_step_api import body


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("protected", ["root", "stages", "onnx", "environment", "candidate_environment"])
def test_sac_previews_refuse_protected_parent_or_environment(tmp_path, monkeypatch, family, protected):
    data, new_data = tmp_path / "data", tmp_path / "candidate_data"
    data.mkdir()
    new_data.mkdir()
    training, artifact = body(data, family)
    with np.load(data / "parent.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    for name in arrays:
        if name.endswith("initial_states"):
            arrays[name] *= .7
    np.savez(new_data / "new.npz", **arrays)
    new = ArtifactRef.from_local_file("new", new_data / "new.npz", kind="dataset", format="npz",
                                     metadata=artifact["metadata"]).to_dict()
    candidate = dict(schema_version="1.0", environment=new,
                     parameters=dict(episodes=2, horizon=4, batch_size=2, lr=.0001, seed=19))
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        created = api.post("/production-orders", json=training)
        assert created.status_code == 202, created.text
        job = created.json()["job_id"]
        assert wait(api, job)["status"] == "succeeded"
        parent_url = f"/jobs/{job}/candidate-parent-validation"
        candidate_url = f"/jobs/{job}/sac-candidates/validate"
        for response in (api.get(parent_url), api.post(candidate_url, json=candidate)):
            assert response.status_code == 200 and response.json()["eligible"], response.text
        root = jobs / job
        directory = dict(root=root, stages=root / "stages", onnx=root / "onnx",
                         environment=data, candidate_environment=new_data)[protected]
        original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.rglob("*") if p.is_file()}
        assert original
        (directory / ".maintainer-store.json").write_text('{"contract":"unverifiable-synthetic-storage"}', encoding="utf-8")
        before = api.get("/jobs").json()
        original_open, original_popen = Path.open, subprocess.Popen
        reads, launches = [], []

        def observe(path, *args, **kwargs):
            mode = args[0] if args else kwargs.get("mode", "r")
            if "r" in mode and path in original:
                reads.append(path)
            return original_open(path, *args, **kwargs)

        def launch(*args, **kwargs):
            launches.append(1)
            return original_popen(*args, **kwargs)

        with monkeypatch.context() as files:
            files.setattr(Path, "open", observe)
            files.setattr(subprocess, "Popen", launch)
            responses = [api.post(candidate_url, json=candidate)]
            if protected != "candidate_environment":
                responses.append(api.get(parent_url))
            for response in responses:
                assert response.status_code == 200, response.text
                assert not response.json()["eligible"], response.text
                assert response.json()["issues"] and not response.json()["observed_hashes"]
        assert not reads and not launches
        assert api.get("/jobs").json() == before
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("phase", ["numerical", "runtime"])
def test_sac_candidate_environment_change_during_preview_is_not_eligible(tmp_path, monkeypatch, family, phase):
    data, new_data = tmp_path / "data", tmp_path / "candidate_data"
    data.mkdir()
    new_data.mkdir()
    training, artifact = body(data, family)
    with np.load(data / "parent.npz", allow_pickle=False) as archive:
        arrays = {name: archive[name].copy() for name in archive.files}
    for name in arrays:
        if name.endswith("initial_states"):
            arrays[name] *= .7
    np.savez(new_data / "new.npz", **arrays)
    new = ArtifactRef.from_local_file("new", new_data / "new.npz", kind="dataset", format="npz",
                                     metadata=artifact["metadata"]).to_dict()
    request = dict(schema_version="1.0", environment=new,
                   parameters=dict(episodes=2, horizon=4, batch_size=2, lr=.0001, seed=19))
    original_data = (new_data / "new.npz").read_bytes()
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as api:
        created = api.post("/production-orders", json=training)
        assert created.status_code == 202, created.text
        job = created.json()["job_id"]
        assert wait(api, job)["status"] == "succeeded"
        before = api.get("/jobs").json()
        original_run, original_recv = subprocess.run, multiprocessing.connection.Connection.recv
        faults = []

        def mark():
            (new_data / ".maintainer-store.json").write_text(
                '{"contract":"unverifiable-synthetic-storage"}', encoding="utf-8")
            faults.append(phase)

        def run(command, *args, **kwargs):
            result = original_run(command, *args, **kwargs)
            if phase == "numerical" and "dsnnml.service.sac_parent_numerical" in command:
                mark()
            return result

        def receive(connection, *args, **kwargs):
            result = original_recv(connection, *args, **kwargs)
            if phase == "runtime" and isinstance(result, dict) and set(result) == {
                    "device", "torch_version", "numpy_version", "torch_threads"}:
                mark()
            return result

        with monkeypatch.context() as system:
            system.setattr(subprocess, "run", run)
            system.setattr(multiprocessing.connection.Connection, "recv", receive)
            response = api.post(f"/jobs/{job}/sac-candidates/validate", json=request)
        assert faults == [phase]
        assert response.status_code == 200, response.text
        assert not response.json()["eligible"] and response.json()["issues"], response.text
        assert response.json()["submission_status"] == "not_available"
        assert api.get("/jobs").json() == before
    assert (new_data / "new.npz").read_bytes() == original_data
