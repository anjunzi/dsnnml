"""Real paired Joint evaluation refuses newly protected extra parent reads."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_managed_joint_progress import joint_request
from tests.service.test_temporal_candidate_api import artifact


def test_joint_assessment_refuses_newly_protected_parent_onnx(tmp_path, monkeypatch):
    _refuses_extra_read(tmp_path, monkeypatch, "onnx")


def test_joint_assessment_refuses_newly_protected_parent_stages(tmp_path, monkeypatch):
    _refuses_extra_read(tmp_path, monkeypatch, "stages")


def _refuses_extra_read(tmp_path, monkeypatch, target):
    jobs = tmp_path / "jobs"
    data = {name: artifact(tmp_path, name, shift)
            for name, shift in (("original", 0.), ("new", .2), ("retention", 0.), ("adaptation", .3))}
    with TestClient(create_app(jobs_dir=jobs)) as api:
        accepted = api.post("/production-orders", json=joint_request(ArtifactRef.from_value(data["original"])))
        assert accepted.status_code == 202, accepted.text
        parent = accepted.json()["job_id"]
        done = wait_for_job(api, parent)
        assert done["status"] == "succeeded", done
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (jobs / parent).rglob("*") if p.is_file()}
    original.update({p: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob("*.npz")})
    start, armed = BaseProcess.start, []
    protected = jobs / parent / target

    def start_process(process, *args, **kwargs):
        if not armed:
            roots = [p for p in jobs.iterdir() if p.is_dir() and p.name != parent and (p / "order.json").is_file()]
            workspace, = roots
            with (tmp_path / "joint-assessment-fault.json").open("x") as stream:
                json.dump(dict(workspace=str(workspace), parent=str(jobs / parent), protected=str(protected)), stream)
            armed.append(workspace)
            with monkeypatch.context() as environment:
                environment.setenv("DSNNML_TEST_JOINT_ASSESSMENT_ROOT", str(tmp_path))
                environment.setenv("PYTHONPATH", str(Path(__file__).parent / "joint_assessment_read_site")
                                   + os.pathsep + os.environ.get("PYTHONPATH", ""))
                return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", start_process)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(f"/jobs/{parent}/candidates", json=dict(
                artifact=data["new"], epochs=1, batch_size=7, device="cpu", reason="late parent read protection",
                assessment=dict(retention_data=data["retention"], adaptation_data=data["adaptation"])))
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            done = wait_for_job(api, child)
            assert armed == [jobs / child]
            observed = [json.loads(row) for row in (tmp_path / "joint-assessment-observed.jsonl").read_text().splitlines()]
            assert observed == [dict(workspace=str(jobs / child), protected=str(protected))]
            audit = tmp_path / "protected-file-opens.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            assert done["status"] == "failed" and "维护任务卷" in done["error"], done
            assert len([e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]) == 1
            assert api.get(f"/jobs/{child}/model").status_code != 200
            assert "candidate_assessment" not in (done.get("summary") or {})
    assert any((jobs / child / "checkpoints/in_progress").glob("*-resume.json"))
    assert any((jobs / child / "checkpoints/in_progress").glob("*.pt"))
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
