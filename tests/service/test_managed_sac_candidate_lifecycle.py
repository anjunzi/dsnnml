"""Maintenance checks at the existing SAC submission and retry HTTP seams."""
import hashlib
import json
import os
import subprocess
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.test_sac_simulation import wait
from tests.service.test_sac_step_api import body


def inputs(tmp_path, family):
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
    request = dict(schema_version="1.0", environment=new, idempotency_key="protected-submission",
                   parameters=dict(episodes=2, horizon=4, batch_size=2, lr=.0001, seed=19))
    return training, request


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("protected", ["root", "stages", "environment", "candidate_environment"])
def test_sac_submission_refuses_protected_parent_before_reservation(tmp_path, monkeypatch, family, protected):
    training, request = inputs(tmp_path, family)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        created = api.post("/production-orders", json=training)
        assert created.status_code == 202, created.text
        parent = created.json()["job_id"]
        assert wait(api, parent)["status"] == "succeeded"
    # Succeeded is a persisted Run status, not a guarantee that the worker's
    # final cleanup has returned. Close its owner before observing submission IO.
    with TestClient(create_app(jobs_dir=jobs)) as api:
        directory = dict(root=jobs / parent, stages=jobs / parent / "stages",
                         environment=tmp_path / "data", candidate_environment=tmp_path / "candidate_data")[protected]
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
            response = api.post(f"/jobs/{parent}/sac-candidates", json=request)
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "SAC_CANDIDATE_PREFLIGHT_FAILED"
        assert not reads and not launches
        assert api.get("/jobs").json() == before
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


@pytest.mark.parametrize("family", ["preset", "designed"])
def test_queued_sac_candidate_rechecks_parent_before_node_launch(tmp_path, monkeypatch, family):
    training, request = inputs(tmp_path, family)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        created = api.post("/production-orders", json=training)
        assert created.status_code == 202, created.text
        parent = created.json()["job_id"]
        assert wait(api, parent)["status"] == "succeeded"
    ready, release = Event(), Event()
    original_replace = os.replace
    held = []

    def hold_completed_stage(src, dst, *args, **kwargs):
        path = Path(dst)
        hold = (not held and path.parent.name == "stages" and path.parent.parent.parent == jobs
                and path.parent.parent.name != parent
                and json.loads(Path(src).read_bytes()).get("status") == "succeeded")
        result = original_replace(src, dst, *args, **kwargs)
        if hold:
            held.append(path)
            ready.set()
            assert release.wait(40), "synthetic filesystem barrier was not released"
        return result

    with TestClient(create_app(jobs_dir=jobs)) as api:
        with monkeypatch.context() as files:
            files.setattr(os, "replace", hold_completed_stage)
            try:
                first = api.post(f"/jobs/{parent}/sac-candidates", json=request)
                assert first.status_code == 202, first.text
                assert ready.wait(40), "first candidate did not reach stage publication"
                queued = api.post(f"/jobs/{parent}/sac-candidates", json={**request, "idempotency_key": "queued"})
                assert queued.status_code == 202, queued.text
                target = queued.json()["job_id"]
                assert api.get(f"/jobs/{target}").json()["status"] == "pending"
                directory = jobs / parent / "stages"
                original = {p: p.read_bytes() for p in directory.iterdir() if p.is_file()}
                (directory / ".maintainer-store.json").write_text(
                    '{"contract":"unverifiable-synthetic-storage"}', encoding="utf-8")
            finally:
                release.set()
            failed = wait(api, target)
            assert failed["status"] == "failed", failed
            assert not (jobs / target / "checkpoints").exists()
            assert api.get(f"/jobs/{target}/model").status_code != 200
            assert all(p.read_bytes() == raw for p, raw in original.items())
        assert api.get(f"/jobs/{parent}").json()["status"] == "succeeded"


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("protected", ["root", "checkpoints", "parent", "environment", "during_manifest", "during_payload"])
def test_sac_retry_refuses_protected_failed_source_without_new_run(tmp_path, monkeypatch, family, protected):
    training, request = inputs(tmp_path, family)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        created = api.post("/production-orders", json=training)
        assert created.status_code == 202, created.text
        parent = created.json()["job_id"]
        assert wait(api, parent)["status"] == "succeeded"
        original_replace = os.replace
        faults = []

        def fail_stage(src, dst, *args, **kwargs):
            path = Path(dst)
            fail = (path.parent.name == "stages" and path.parent.parent.parent == jobs
                    and path.parent.parent.name != parent
                    and json.loads(Path(src).read_bytes()).get("status") == "succeeded")
            result = original_replace(src, dst, *args, **kwargs)
            if fail:
                faults.append(str(path))
                raise OSError("synthetic completed stage publication fault")
            return result

        with monkeypatch.context() as files:
            files.setattr(os, "replace", fail_stage)
            response = api.post(f"/jobs/{parent}/sac-candidates", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            assert wait(api, source)["status"] == "failed"
        assert len(faults) == 1
        retry = dict(idempotency_key="protected-retry", reason="synthetic maintenance check")
        baseline = api.post(f"/jobs/{source}/retry/validate", json=retry)
        assert baseline.status_code == 200 and baseline.json()["eligible"], baseline.text
        directory = dict(root=jobs / source, checkpoints=jobs / source / "checkpoints",
                         parent=jobs / parent, environment=tmp_path / "candidate_data",
                         during_manifest=jobs / source / "checkpoints",
                         during_payload=jobs / source / "checkpoints")[protected]
        original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.rglob("*") if p.is_file()}
        assert original
        marker = directory / ".maintainer-store.json"
        late = protected.startswith("during_")
        if not late:
            marker.write_text('{"contract":"unverifiable-synthetic-storage"}', encoding="utf-8")
        before = api.get("/jobs").json()
        original_open = Path.open
        reads, faults = [], []

        def observe(path, *args, **kwargs):
            mode = args[0] if args else kwargs.get("mode", "r")
            if "r" in mode and path in original:
                reads.append(path)
                if late and not faults and path.suffix == (".json" if protected == "during_manifest" else ".pt"):
                    marker.write_text('{"contract":"unverifiable-synthetic-storage"}', encoding="utf-8")
                    faults.append(path)
            return original_open(path, *args, **kwargs)

        with monkeypatch.context() as files:
            files.setattr(Path, "open", observe)
            preview = api.post(f"/jobs/{source}/retry/validate", json=retry)
            assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
            refused = api.post(f"/jobs/{source}/retry", json=retry)
            assert refused.status_code == 409, refused.text
        assert len(faults) == 1 if late else not reads
        assert api.get("/jobs").json() == before
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
