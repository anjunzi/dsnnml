"""Real Joint HTTP authority reads must respect maintenance protection."""
import hashlib
from multiprocessing.process import BaseProcess
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_joint_temporal import request, source


@pytest.mark.parametrize("entry", ["candidate-parent-validation", "candidates/validate", "candidates"])
def test_joint_authority_refuses_before_opening_protected_replicas(tmp_path, monkeypatch, entry):
    artifact = source(tmp_path)
    training = request(artifact)
    training["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        accepted = api.post("/production-orders", json=training)
        assert accepted.status_code == 202, accepted.text
        parent = accepted.json()["job_id"]
        done = wait_for_job(api, parent)
        assert done["status"] == "succeeded", done
        normal = api.get(f"/jobs/{parent}/candidate-parent-validation")
        assert normal.status_code == 200 and normal.json()["eligible"], normal.text
        root = jobs / parent
        original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
        with (root / ".maintainer-store.json").open("x") as stream:
            stream.write('{"contract":"unverifiable-synthetic-storage"}')
        before = api.get("/jobs").json()
        opener, reads = Path.open, []

        def open_file(path, *args, **kwargs):
            mode = args[0] if args else kwargs.get("mode", "r")
            if "r" in mode and path in {root / "order.json", root / "status.json"}:
                reads.append(path.name)
            return opener(path, *args, **kwargs)

        with monkeypatch.context() as boundary:
            boundary.setattr(Path, "open", open_file)
            url = f"/jobs/{parent}/{entry}"
            result = api.get(url) if entry == "candidate-parent-validation" else api.post(
                url, json=dict(artifact=artifact.to_dict(), reason="protected Joint authority", epochs=1, device="cpu"))
        if entry == "candidates":
            assert result.status_code == 409, result.text
        else:
            assert result.status_code == 200 and not result.json()["eligible"], result.text
            assert not result.json()["observed_hashes"]
        assert not reads, reads
        assert api.get("/jobs").json() == before
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


@pytest.mark.parametrize("execution_mode", ["thread", "process"])
def test_joint_retry_refuses_protected_failed_authority_without_read_or_new_run(tmp_path, monkeypatch, execution_mode):
    artifact = source(tmp_path)
    training = request(artifact)
    training["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    with np.load(artifact.local_path()) as arrays:
        times, fields = arrays["times"], arrays["snapshots"] + np.float32(.2)
    path = tmp_path / "new.npz"
    np.savez(path, times=times, snapshots=fields)
    metadata = {**artifact.metadata, "contract_id": "same-grid-temporal-v1", "dataset_version": "new-v1",
                "point_ids": ["a", "b", "c"], "field_variables": ["pressure"]}
    changed = ArtifactRef.from_local_file("new", path, kind="dataset", format="npz", metadata=metadata).to_dict()
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, execution_mode=execution_mode)) as api:
        accepted = api.post("/production-orders", json=training)
        assert accepted.status_code == 202, accepted.text
        parent = accepted.json()["job_id"]
        done = wait_for_job(api, parent)
        assert done["status"] == "succeeded", done
        start, faults = BaseProcess.start, []

        def start_process(process, *args, **kwargs):
            if not faults:
                candidates = [p for p in jobs.iterdir() if p.is_dir() and p.name != parent
                              and (p / "order.json").is_file()]
                assert len(candidates) == 1
                # External filesystem fault: a directory cannot be an ONNX file.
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
        assert len(faults) == 1
        if execution_mode == "process":
            quarantine = failed["artifact_quarantine"]
            assert quarantine["complete"] and quarantine["entries"] == [{
                "source": "onnx", "destination": "_incomplete/final-artifacts/onnx",
                "status": "quarantined", "error": ""}]
            assert not faults[0].exists()
            assert (jobs / child / "_incomplete/final-artifacts/onnx/blackbox_step.onnx").is_dir()
        else:
            assert faults[0].is_dir()
        assert failed["status"] == "failed", failed
        assert [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
        retry = dict(idempotency_key="protected-failure", reason="retry unchanged")
        normal = api.post(f"/jobs/{child}/retry/validate", json=retry)
        assert normal.status_code == 200 and normal.json()["eligible"], normal.text
        root = jobs / child
        original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
        with (root / ".maintainer-store.json").open("x") as stream:
            stream.write('{"contract":"unverifiable-synthetic-storage"}')
        before = api.get("/jobs").json()
        opener, reads = Path.open, []

        def open_file(path, *args, **kwargs):
            mode = args[0] if args else kwargs.get("mode", "r")
            if "r" in mode and path in {root / "order.json", root / "status.json"}:
                reads.append(path.name)
            return opener(path, *args, **kwargs)

        with monkeypatch.context() as boundary:
            boundary.setattr(Path, "open", open_file)
            preview = api.post(f"/jobs/{child}/retry/validate", json=retry)
            refused = api.post(f"/jobs/{child}/retry", json=retry)
        assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
        assert refused.status_code == 409, refused.text
        assert not reads, reads
        assert api.get("/jobs").json() == before
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
