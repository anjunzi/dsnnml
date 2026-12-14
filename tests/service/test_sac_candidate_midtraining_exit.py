"""Existing HTTP recovery after real owner exit at a complete SAC episode."""
import hashlib
import json
import os
import signal
import sys
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.owned_process_support import _await, _observe_node
from tests.service.test_combination_service_exit import _interrupt
from tests.service.test_managed_sac_candidate_lifecycle import inputs
from tests.service.test_sac_simulation import wait


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="real Linux owner and node exit")
@pytest.mark.parametrize("family,session", [
    ("preset", None), ("designed", None), ("preset", "inherited"), ("designed", "isolated")])
def test_candidate_midtraining_owner_exit_resumes_first_complete_episode(tmp_path, family, session, monkeypatch):
    training, request = inputs(tmp_path, family)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        created = api.post("/production-orders", json=training)
        assert created.status_code == 202, created.text
        parent = created.json()["job_id"]
        assert wait(api, parent)["status"] == "succeeded"
    gate = tmp_path / "exit"
    observed = []

    def pin_children(node):
        children = [json.loads((gate / f"descendant-{i}.json").read_text()) for i in (1, 2)]
        assert children[0]["parent"] == children[1]["pid"] and children[1]["parent"] == node["pid"]
        for child in children:
            observed.append(_observe_node(child["pid"]))

    try:
        with monkeypatch.context() as env:
            if session:
                env.setenv("DSNNML_TEST_EXIT_DESCENDANTS", "2")
                env.setenv("DSNNML_TEST_EXIT_DESCENDANT_SESSION", session)
            source = _interrupt(gate, jobs, request, "thread", 1,
                                endpoint=f"/jobs/{parent}/sac-candidates",
                                before_exit=pin_children if session else None)
        if session:
            with TestClient(create_app(jobs_dir=jobs)) as api:
                pre = api.post(f"/jobs/{source}/retry/validate", json={"idempotency_key": "tree-check"})
                assert pre.status_code == 200
                if any(alive() for alive, _ in observed):
                    assert not pre.json()["eligible"], "retry offered with live descendants"
                assert _await(lambda: all(not alive() for alive, _ in observed), 5)
    finally:
        if gate.exists():
            (gate / "release-descendants").touch()
        for _, close in observed:
            close()
    checkpoint = jobs / source / "checkpoints/in_progress"
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoint.iterdir() if p.is_file()}
    assert original
    with TestClient(create_app(jobs_dir=jobs)) as api:
        assert api.get(f"/jobs/{source}").json()["status"] == "failed"
        body = dict(idempotency_key="midtraining-owner-exit")
        preview = api.post(f"/jobs/{source}/retry/validate", json=body)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        response = api.post(f"/jobs/{source}/retry", json=body)
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = wait(api, target)
        assert result["status"] == "succeeded", result
        assert result["summary"]["resumed_from_episode"] == 1
        assert result["summary"]["resume_source_job_id"] == source
        assert result["summary"]["updates"] == 7
        assert api.get(f"/jobs/{target}/model").status_code == 200
        replay = api.post(f"/jobs/{source}/retry", json=body)
        assert replay.status_code == 202 and replay.json()["job_id"] == target
        assert replay.json()["idempotent_replay"]
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


@pytest.mark.skipif(sys.platform != "linux", reason="Linux supervisor exit")
def test_supervisor_loss_before_settlement_keeps_checkpoint_but_refuses_retry(tmp_path, monkeypatch):
    training, request = inputs(tmp_path, "preset")
    jobs, gate = tmp_path / "jobs", tmp_path / "gate"
    gate.mkdir()
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent = api.post("/production-orders", json=training).json()["job_id"]
        assert wait(api, parent)["status"] == "succeeded"
        with monkeypatch.context() as env:
            env.setenv("DSNNML_TEST_EXIT_GATE_ROOT", str(gate))
            env.setenv("DSNNML_TEST_EXIT_GATE_JOBS", str(jobs))
            env.setenv("DSNNML_TEST_EXIT_GATE_EPOCH", "1")
            env.setenv("PYTHONPATH", str(Path(__file__).parent / "combination_exit_site")
                       + os.pathsep + os.environ.get("PYTHONPATH", ""))
            source = api.post(f"/jobs/{parent}/sac-candidates", json=request).json()["job_id"]
            assert _await(lambda: (gate / "node.json").exists(), 45)
            node = json.loads((gate / "node.json").read_text())
            assert node["run_id"] == source
            supervisor = node["parent"]
            assert supervisor > 1 and supervisor != os.getpid()
            assert os.waitid(os.P_PID, supervisor, os.WEXITED | os.WNOHANG | os.WNOWAIT) is None
            assert int(Path(f"/proc/{node['pid']}/stat").read_text().rsplit(") ", 1)[1].split()[1]) == supervisor
            alive, close = _observe_node(node["pid"])
            try:
                os.kill(supervisor, signal.SIGKILL)
                assert _await(lambda: not alive(), 5)
            finally:
                (gate / "release-node").touch()
                close()
            assert wait(api, source)["status"] == "failed"
        body = {"idempotency_key": "lost-supervisor"}
        pre = api.post(f"/jobs/{source}/retry/validate", json=body)
        assert not pre.json()["eligible"] and pre.json()["issues"][0]["code"] == "RECOVERY_STOP_UNVERIFIED"
        assert api.post(f"/jobs/{source}/retry", json=body).status_code == 409
        assert list((jobs / source / "checkpoints/in_progress").glob("*-resume.json"))


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("after_start", [False, True], ids=["before-start", "before-bind"])
def test_candidate_interrupted_launch_cannot_be_backfilled_or_retried(tmp_path, monkeypatch, family, after_start):
    training, request = inputs(tmp_path, family)
    jobs = tmp_path / "jobs"
    original_start = BaseProcess.start
    interrupted, owned = [], []

    def start(process):
        if process.name.startswith("dsnnml-node-"):
            interrupted.append(process.name)
            if after_start:
                original_start(process)
                owned.append(process)
            raise OSError("synthetic OS startup failure before durable process binding")
        return original_start(process)

    with TestClient(create_app(jobs_dir=jobs)) as api:
        created = api.post("/production-orders", json=training)
        assert created.status_code == 202, created.text
        parent = created.json()["job_id"]
        assert wait(api, parent)["status"] == "succeeded"
        with monkeypatch.context() as boundary:
            boundary.setattr(BaseProcess, "start", start)
            response = api.post(f"/jobs/{parent}/sac-candidates", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = wait(api, source)
        assert len(interrupted) == 1 and failed["status"] == "failed", failed
        assert all(not process.is_alive() for process in owned)
        assert api.get(f"/jobs/{source}/model").status_code != 200
        assert not list((jobs / source).rglob("*-resume.json"))
    for _ in range(2):
        with TestClient(create_app(jobs_dir=jobs)) as api:
            before = api.get("/jobs").json()
            body = dict(idempotency_key="interrupted-start")
            preview = api.post(f"/jobs/{source}/retry/validate", json=body)
            assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
            assert preview.json()["issues"][0]["code"] == "RECOVERY_STOP_UNVERIFIED"
            rejected = api.post(f"/jobs/{source}/retry", json=body)
            assert rejected.status_code == 409, rejected.text
            assert rejected.json()["error"]["code"] == "RECOVERY_STOP_UNVERIFIED"
            assert api.get("/jobs").json() == before
