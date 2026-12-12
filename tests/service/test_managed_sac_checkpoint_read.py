"""Real SAC retry workers must reject protection before consuming loaded progress."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.sac_candidate_fault import install as candidate_fault
from tests.service.supervised_checkpoint_fault import configure
from tests.service.supervised_checkpoint_fault import runner as supervised_runner
from tests.service.test_sac_step_reopen import submission, terminal


def test_sac_retry_refuses_protection_after_checkpoint_loader_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch)


def test_sac_retry_refuses_protected_source_before_manifest_open(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="before_manifest")


@pytest.mark.parametrize("phase,candidate,protect,step", [
    (phase, candidate, protect, step)
    for phase in ("loader_close", "before_manifest")
    for candidate in (False, True)
    for protect in (False, True)
    for step in (False, True)
    if not (not candidate and protect and step)
])
def test_sac_source_read_boundaries(tmp_path, monkeypatch, phase, candidate, protect, step):
    _execute(tmp_path, monkeypatch, phase=phase, protect=protect, candidate=candidate, step=step)


@pytest.mark.parametrize("candidate", [False, True])
@pytest.mark.parametrize("protect", [False, True])
@pytest.mark.parametrize("step", [False, True])
def test_designed_sac_source_loader_close(tmp_path, monkeypatch, candidate, protect, step):
    _execute(tmp_path, monkeypatch, protect=protect, candidate=candidate, family="designed", step=step)


def _execute(tmp_path, monkeypatch, *, phase="loader_close", protect=True, candidate=False, family="preset", step=True):
    jobs = tmp_path / "jobs"
    control = tmp_path / "node-fault.json"
    configure(control)
    with TestClient(create_app(jobs_dir=jobs, runner=None if candidate else supervised_runner(control))) as api:
        endpoint, request, parent = submission(api, tmp_path, family, candidate)
        parameters = request["parameters"] if candidate else request["recipe_snapshot"]["nodes"][0]["parameters"]
        parameters["checkpoint_interval_steps"] = int(step)
        fault = dict(mode="batch") if step else dict(mode="native", names=["policy.pt"])
        configure(control, **fault, message="synthetic SAC source failure")
        with monkeypatch.context() as boundary:
            if candidate:
                candidate_fault(boundary, jobs, control)
            response = api.post(endpoint, json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = terminal(api, source)
            assert failed["status"] == "failed" and "SAC source failure" in failed["error"], failed
    source_root = jobs / source
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_root.rglob("*") if p.is_file()}
    if parent:
        original.update({p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (jobs / parent).rglob("*") if p.is_file()})
    original.update({p: hashlib.sha256(p.read_bytes()).hexdigest() for p in tmp_path.glob("*.npz")})
    payload, = (source_root / "checkpoints/in_progress").glob("*.pt")
    start, armed = BaseProcess.start, []

    def launch(process, *args, **kwargs):
        for workspace in jobs.iterdir():
            if not workspace.is_dir() or workspace.name in {parent, source} or not (workspace / "order.json").is_file():
                continue
            stages = [json.loads(p.read_text()) for p in (workspace / "stages").glob("*.json")]
            if not armed and any(s["component"] == "SACAgent" and s["status"] == "running" for s in stages):
                config = "load-close-fault.json" if phase == "loader_close" else "source-read-fault.json"
                with (tmp_path / config).open("x") as stream:
                    json.dump(dict(target=str(payload), protect=protect, workspace=str(workspace)), stream)
                armed.append(workspace)
                with monkeypatch.context() as environment:
                    variable, site = (("DSNNML_TEST_LOAD_CLOSE_ROOT", "checkpoint_load_close_site") if phase == "loader_close"
                                      else ("DSNNML_TEST_SOURCE_READ_ROOT", "source_manifest_site"))
                    environment.setenv(variable, str(tmp_path))
                    environment.setenv("PYTHONPATH", str(Path(__file__).parent / site)
                                       + os.pathsep + os.environ.get("PYTHONPATH", ""))
                    return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", launch)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "protected-read"})
            assert accepted.status_code == 202, accepted.text
            retry = accepted.json()["job_id"]
            done = terminal(api, retry)
            assert armed == [jobs / retry], done
            if phase == "loader_close":
                observed = json.loads((tmp_path / "load-close-observed.json").read_text())
                assert observed["file"] == str(payload) and observed["stream_closed"] and observed["read_calls"] > 0
                assert not (tmp_path / "protected-file-opens.jsonl").exists()
            else:
                observed = json.loads((tmp_path / "source-read-observed.json").read_text())
                assert observed["source"] == str(payload.parent)
                audit = tmp_path / "protected-source-opens.jsonl"
                assert not audit.exists(), audit.read_text() if audit.exists() else ""
            assert observed["protected"] is protect
            if protect:
                assert done["status"] == "failed" and "维护任务卷" in done["error"], done
                assert not [e for e in api.get(f"/jobs/{retry}/events").json() if e["event"] == "epoch"]
                assert not list((jobs / retry / "checkpoints/in_progress").glob("*.pt"))
                assert api.get(f"/jobs/{retry}/model").status_code != 200
            else:
                assert done["status"] == "succeeded", done
                assert done["summary"]["resumed_from_episode"] == (0 if step else 2)
                if step:
                    assert done["summary"]["resumed_from_step"] == 1
                assert done["summary"]["resume_source_job_id"] == source
                assert api.get(f"/jobs/{retry}/model").status_code == 200
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
