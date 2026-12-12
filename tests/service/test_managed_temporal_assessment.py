"""Real composition assessment must recheck earlier dataset read roles."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_managed_joint_progress import joint_request
from tests.service.test_temporal_candidate_api import artifact, parent_job


@pytest.mark.parametrize("family", ["joint", "staged"])
def test_temporal_assessment_refuses_earlier_role_protected_by_later_read(tmp_path, monkeypatch, family):
    datasets = {}
    for name, shift in (("new", .2), ("retention", 0.), ("adaptation", .3)):
        folder = tmp_path / name
        folder.mkdir()
        datasets[name] = artifact(folder, name, shift)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        if family == "joint":
            original = ArtifactRef.from_value(artifact(tmp_path, "original", 0.))
            accepted = api.post("/production-orders", json=joint_request(original))
            assert accepted.status_code == 202, accepted.text
            parent = accepted.json()["job_id"]
            done = wait_for_job(api, parent)
            assert done["status"] == "succeeded", done
        else:
            parent = parent_job(api, tmp_path)
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                for p in (jobs / parent).rglob("*") if p.is_file()}
    paths = {name: ArtifactRef.from_value(value).local_path() for name, value in datasets.items()}
    original.update({p: hashlib.sha256(p.read_bytes()).hexdigest() for p in paths.values()})
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        if not armed:
            with (tmp_path / "candidate-read-fault.json").open("x") as stream:
                json.dump(dict(mode="cross_role", jobs=str(jobs), parent=parent,
                               target=str(paths["retention"].parent),
                               triggers=[str(paths[name]) for name in ("retention", "adaptation")]), stream)
            armed.append(1)
        return start(process, *args, **kwargs)

    fixture = Path(__file__).parent / "candidate_read_site"
    with monkeypatch.context() as boundary:
        boundary.setenv("DSNNML_TEST_CANDIDATE_READ_ROOT", str(tmp_path))
        boundary.setenv("PYTHONPATH", str(fixture) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        boundary.setattr(BaseProcess, "start", start_process)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            body = dict(artifact=datasets["new"], epochs=1, batch_size=7, device="cpu", reason="paired read protection",
                        assessment={"retention_data": datasets["retention"], "adaptation_data": datasets["adaptation"]})
            accepted = api.post(f"/jobs/{parent}/candidates", json=body)
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            done = wait_for_job(api, child)
            observed = json.loads((tmp_path / "candidate-read-fault-observed.json").read_text())
            assert armed == [1] and observed == dict(event="cross_role", file=str(paths["adaptation"]),
                                                    protected=str(paths["retention"]))
            assert done["status"] == "failed" and "维护任务卷" in done["error"], done
            assert len([e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]) == 1
            assert api.get(f"/jobs/{child}/model").status_code != 200
            assert "candidate_assessment" not in (done.get("summary") or {})
            assert len(api.get("/jobs").json()["jobs"]) == 2
    assert any((jobs / child / "checkpoints/in_progress").glob("*-resume.json"))
    assert any((jobs / child / "checkpoints/in_progress").glob("*.pt"))
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
