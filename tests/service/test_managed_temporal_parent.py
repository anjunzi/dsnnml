"""Actual staged temporal workers must protect their preliminary parent reads."""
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
from tests.service.test_temporal_candidate_api import artifact, parent_job


@pytest.mark.parametrize("protected", ["root", "stages"])
def test_temporal_worker_refuses_protected_preliminary_parent(tmp_path, monkeypatch, protected):
    _refuses_parent(tmp_path, monkeypatch, protected)


def test_temporal_worker_rechecks_parent_after_new_data_read(tmp_path, monkeypatch):
    _refuses_parent(tmp_path, monkeypatch, "late_stages")


def test_temporal_worker_rechecks_parent_after_completed_epoch(tmp_path, monkeypatch):
    _refuses_parent(tmp_path, monkeypatch, "after_epoch")


def _refuses_parent(tmp_path, monkeypatch, protected):
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent = parent_job(api, tmp_path)
    root = jobs / parent
    stages = [p for p in (root / "stages").glob("*.json")
              if json.loads(p.read_text())["component"] == "LSTMBlackbox"]
    assert len(stages) == 1
    trigger = root / "order.json" if protected == "root" else stages[0]
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}
    folder = tmp_path / "new-data"
    folder.mkdir()
    new = artifact(folder, "new", .2)
    data_path = ArtifactRef.from_value(new).local_path()
    original[data_path] = hashlib.sha256(data_path.read_bytes()).hexdigest()
    late = protected == "late_stages"
    completed = protected == "after_epoch"
    if late:
        trigger = data_path
    target = root / "stages" if late or completed else trigger.parent
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        if not armed:
            with (tmp_path / "candidate-read-fault.json").open("x") as stream:
                mode = "after_epoch" if completed else "read_close" if late else "audit_read"
                json.dump(dict(mode=mode, jobs=str(jobs), parent=parent,
                               target=str(target), trigger=str(trigger)), stream)
            if not (late or completed):
                with (target / ".maintainer-store.json").open("x") as stream:
                    stream.write('{"contract":"unverifiable-synthetic-storage"}')
            armed.append(1)
        return start(process, *args, **kwargs)

    fixture = Path(__file__).parent / "candidate_read_site"
    with monkeypatch.context() as boundary:
        boundary.setenv("DSNNML_TEST_CANDIDATE_READ_ROOT", str(tmp_path))
        boundary.setenv("PYTHONPATH", str(fixture) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        boundary.setattr(BaseProcess, "start", start_process)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(f"/jobs/{parent}/candidates", json=dict(
                artifact=new, epochs=1, batch_size=7, device="cpu", reason="protected staged parent"))
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            done = wait_for_job(api, child)
            assert armed == [1] and done["status"] == "failed", done
            audit = tmp_path / "protected-file-opens.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            assert "维护任务卷" in done["error"], done
            if late:
                assert json.loads((tmp_path / "candidate-read-fault-observed.json").read_text()) == {
                    "event": "read_close", "file": str(trigger)}
            if completed:
                assert json.loads((tmp_path / "candidate-read-fault-observed.json").read_text()) == {
                    "run_id": child, "completed_epoch": 1}
            assert len([e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]) == int(completed)
            assert api.get(f"/jobs/{child}/model").status_code != 200
            succeeded = [s for s in api.get(f"/jobs/{child}/stages").json() if s["status"] == "succeeded"]
            assert [s["component"] for s in succeeded] == (["PODReducer"] if completed else [])
            assert len(api.get("/jobs").json()["jobs"]) == 2
    if completed:
        assert any((jobs / child / "checkpoints/in_progress").glob("*-resume.json"))
        assert any((jobs / child / "checkpoints/in_progress").glob("*.pt"))
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
