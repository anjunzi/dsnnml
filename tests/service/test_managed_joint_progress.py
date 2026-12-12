"""Joint nested recovery files through real CPU HTTP, not internal gate mocks."""
import hashlib
from contextlib import contextmanager
from multiprocessing.process import BaseProcess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_joint_temporal import request, source


@pytest.fixture(params=["thread", "process"])
def failed_candidate(tmp_path, monkeypatch, request):
    artifact = source(tmp_path)
    training = joint_request(artifact)
    with np.load(artifact.local_path()) as arrays:
        times, fields = arrays["times"], arrays["snapshots"] + np.float32(.2)
    path = tmp_path / "new.npz"
    np.savez(path, times=times, snapshots=fields)
    metadata = {**artifact.metadata, "contract_id": "same-grid-temporal-v1", "dataset_version": "new-v1",
                "point_ids": ["a", "b", "c"], "field_variables": ["pressure"]}
    changed = ArtifactRef.from_local_file("new", path, kind="dataset", format="npz", metadata=metadata).to_dict()
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, execution_mode=request.param)) as api:
        accepted = api.post("/production-orders", json=training)
        assert accepted.status_code == 202, accepted.text
        parent = accepted.json()["job_id"]
        done = wait_for_job(api, parent)
        assert done["status"] == "succeeded", done
        parent_bytes = _digests(jobs / parent)
        start, faults = BaseProcess.start, []

        def start_process(process, *args, **kwargs):
            if not faults:
                candidates = [p for p in jobs.iterdir() if p.is_dir() and p.name != parent
                              and (p / "order.json").is_file()]
                assert len(candidates) == 1
                target = candidates[0] / "onnx/blackbox_step.onnx"
                target.mkdir(parents=True)
                faults.append(target)
            return start(process, *args, **kwargs)

        with monkeypatch.context() as boundary:
            boundary.setattr(BaseProcess, "start", start_process)
            accepted = api.post(f"/jobs/{parent}/candidates", json=dict(
                artifact=changed, reason="synthetic export failure", epochs=1, batch_size=7, device="cpu"))
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            failed = wait_for_job(api, child)
        assert len(faults) == 1 and failed["status"] == "failed" and "IsADirectoryError" in failed["error"], failed
        assert len([e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]) == 1
        normal = api.post(f"/jobs/{child}/retry/validate", json={})
        assert normal.status_code == 200 and normal.json()["eligible"], normal.text
        source_bytes = _digests(jobs / child)
        yield api, jobs, parent, child
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in parent_bytes.items())
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in source_bytes.items())


def joint_request(artifact):
    body = request(artifact)
    body["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    return body


def _digests(root):
    return {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def _protect(directory):
    with (directory / ".maintainer-store.json").open("x") as stream:
        stream.write('{"contract":"unverifiable-synthetic-storage"}')


def test_joint_retry_refuses_nested_progress_before_opening(failed_candidate, monkeypatch):
    api, jobs, _, child = failed_candidate
    progress = jobs / child / "checkpoints/in_progress"
    _protect(progress)
    opener, reads = Path.open, []

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if "r" in mode and path.parent == progress and path.suffix in {".pt", ".json"} and not path.name.startswith("."):
            reads.append(path.name)
        return opener(path, *args, **kwargs)

    before = api.get("/jobs").json()
    with monkeypatch.context() as boundary:
        boundary.setattr(Path, "open", open_file)
        preview = api.post(f"/jobs/{child}/retry/validate", json={})
        assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
        refused = api.post(f"/jobs/{child}/retry", json={})
    assert refused.status_code == 409, refused.text
    assert not reads, reads
    assert api.get("/jobs").json() == before


def test_joint_retry_rechecks_progress_after_later_parent_observation(failed_candidate, monkeypatch):
    api, jobs, parent, child = failed_candidate
    progress = jobs / child / "checkpoints/in_progress"
    opener, checkpoint_reads, protected, unsafe_reads = Path.open, [], [], []

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if "r" in mode:
            if path.parent == progress and path.suffix == ".pt":
                checkpoint_reads.append(path)
                if protected:
                    unsafe_reads.append(path)
            if checkpoint_reads and not protected and path == jobs / parent / "order.json":
                _protect(progress)
                protected.append(path)
        return opener(path, *args, **kwargs)

    before = api.get("/jobs").json()
    with monkeypatch.context() as boundary:
        boundary.setattr(Path, "open", open_file)
        preview = api.post(f"/jobs/{child}/retry/validate", json={})
        assert checkpoint_reads and len(protected) == 1
        assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
        refused = api.post(f"/jobs/{child}/retry", json={})
    assert refused.status_code == 409 and not unsafe_reads, refused.text
    assert api.get("/jobs").json() == before


@pytest.fixture
def unstarted_candidate(tmp_path, monkeypatch):
    artifact = source(tmp_path)
    with np.load(artifact.local_path()) as arrays:
        times, fields = arrays["times"], arrays["snapshots"] + np.float32(.2)
    path = tmp_path / "new.npz"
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
        parent_bytes = _digests(jobs / parent)
        faults = []

        def fail_start(process, *args, **kwargs):
            faults.append(1)
            raise OSError("synthetic OS process startup refusal")

        with monkeypatch.context() as boundary:
            boundary.setattr(BaseProcess, "start", fail_start)
            accepted = api.post(f"/jobs/{parent}/candidates", json=dict(
                artifact=changed, reason="synthetic startup failure", epochs=1, batch_size=7, device="cpu"))
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            failed = wait_for_job(api, child)
        assert faults and failed["status"] == "failed" and "synthetic OS" in failed["error"], failed
        assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
        body = dict(mode="from_parent", idempotency_key="guarded-restart", reason="explicit restart")
        normal = api.post(f"/jobs/{child}/restart/validate", json=body)
        assert normal.status_code == 200 and normal.json()["eligible"], normal.text
        stages = api.get(f"/jobs/{child}/stages").json()
        assert len(stages) == 1 and stages[0]["status"] == "failed", stages
        source_bytes = _digests(jobs / child)
        yield api, jobs / child, body
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in parent_bytes.items())
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in source_bytes.items())


def test_joint_restart_refuses_before_enumerating_protected_stages(unstarted_candidate, monkeypatch):
    api, root, body = unstarted_candidate
    stages = root / "stages"
    original_files = set(stages.iterdir())
    _protect(stages)
    iterator, opener, listed, reads = Path.iterdir, Path.open, [], []

    def list_directory(path):
        if path == stages:
            listed.append(path)
        return iterator(path)

    def open_file(path, *args, **kwargs):
        mode = args[0] if args else kwargs.get("mode", "r")
        if "r" in mode and path in original_files:
            reads.append(path)
        return opener(path, *args, **kwargs)

    before = api.get("/jobs").json()
    with monkeypatch.context() as boundary:
        boundary.setattr(Path, "iterdir", list_directory)
        boundary.setattr(Path, "open", open_file)
        preview = api.post(f"/jobs/{root.name}/restart/validate", json=body)
        refused = api.post(f"/jobs/{root.name}/restart", json=body)
    assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
    assert refused.status_code == 409, refused.text
    assert not listed and not reads, (listed, reads)
    assert api.get("/jobs").json() == before


@pytest.mark.parametrize("protected", ["stages", "checkpoints"])
def test_joint_restart_rechecks_paths_after_stage_read(unstarted_candidate, monkeypatch, protected):
    api, root, body = unstarted_candidate
    stage, = (root / "stages").glob("*.json")
    opener, fired = Path.open, []

    @contextmanager
    def after_close(stream):
        with stream:
            yield stream
        if not fired:
            target = root / protected
            target.mkdir(exist_ok=True)
            _protect(target)
            fired.append(target)

    def open_file(path, *args, **kwargs):
        stream = opener(path, *args, **kwargs)
        mode = args[0] if args else kwargs.get("mode", "r")
        return after_close(stream) if path == stage and "r" in mode and not fired else stream

    before = api.get("/jobs").json()
    with monkeypatch.context() as boundary:
        boundary.setattr(Path, "open", open_file)
        preview = api.post(f"/jobs/{root.name}/restart/validate", json=body)
        refused = api.post(f"/jobs/{root.name}/restart", json=body)
    assert fired == [root / protected]
    assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
    assert refused.status_code == 409 and api.get("/jobs").json() == before, refused.text
