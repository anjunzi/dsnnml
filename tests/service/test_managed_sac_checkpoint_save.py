"""SAC HTTP progress persistence respects protection; no stop-contract change."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_managed_sac_candidate_lifecycle import inputs
from tests.service.test_sac_step_api import body


def test_sac_save_refuses_protection_after_payload_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="payload_close")


def test_sac_candidate_save_refuses_protection_after_payload_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="payload_close", candidate=True)


@pytest.mark.parametrize("candidate", [False, True])
@pytest.mark.parametrize("phase", ["payload_published", "manifest_close", "prune_scan", "normal"])
def test_sac_save_boundaries_and_normal_delivery(tmp_path, monkeypatch, candidate, phase):
    _execute(tmp_path, monkeypatch, phase=phase, candidate=candidate)


@pytest.mark.parametrize("candidate", [False, True])
@pytest.mark.parametrize("phase", ["payload_close", "normal"])
def test_sac_step_save_protection_and_normal_delivery(tmp_path, monkeypatch, candidate, phase):
    _execute(tmp_path, monkeypatch, phase=phase, candidate=candidate, step=True)


@pytest.mark.parametrize("candidate", [False, True])
@pytest.mark.parametrize("step", [False, True])
@pytest.mark.parametrize("phase", ["payload_close", "normal"])
def test_designed_sac_save_protection_and_normal_delivery(tmp_path, monkeypatch, candidate, step, phase):
    _execute(tmp_path, monkeypatch, phase=phase, candidate=candidate, step=step, family="designed")


def _hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def _execute(tmp_path, monkeypatch, *, phase, candidate=False, step=False, family="preset"):
    request, child = inputs(tmp_path, family) if candidate else body(tmp_path, family)
    request["initialization_policy"] = "fresh"
    request["recipe_snapshot"]["nodes"][0]["parameters"]["checkpoint_interval_steps"] = int(step and not candidate)
    data = tmp_path / "data/parent.npz" if candidate else tmp_path / "parent.npz"
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    jobs = tmp_path / "jobs"
    parent, parent_before, new_data_before = None, None, None
    endpoint = "/production-orders"
    if candidate:
        request["recipe_snapshot"]["nodes"][0]["parameters"]["episodes"] = 1
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(endpoint, json=request)
            assert accepted.status_code == 202, accepted.text
            parent = accepted.json()["job_id"]
            done = wait_for_job(api, parent)
            assert done["status"] == "succeeded", done
        parent_before = _hashes(jobs / parent)
        new_data_before = _hashes(tmp_path / "candidate_data")
        request = child
        request["parameters"]["checkpoint_interval_steps"] = int(step)
        endpoint = f"/jobs/{parent}/sac-candidates"
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        for workspace in jobs.iterdir():
            if not workspace.is_dir() or workspace.name == parent or not (workspace / "order.json").is_file():
                continue
            stages = [json.loads(p.read_text()) for p in (workspace / "stages").glob("*.json")]
            if not armed and any(s["component"] == "SACAgent" and s["status"] == "running" for s in stages):
                with (tmp_path / "checkpoint-save-fault.json").open("x") as stream:
                    json.dump(dict(workspace=str(workspace), phase=phase), stream)
                armed.append(workspace)
                with monkeypatch.context() as environment:
                    environment.setenv("DSNNML_TEST_CHECKPOINT_SAVE_ROOT", str(tmp_path))
                    environment.setenv("PYTHONPATH", str(Path(__file__).parent / "checkpoint_save_site")
                                       + os.pathsep + os.environ.get("PYTHONPATH", ""))
                    return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", start_process)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(endpoint, json=request)
            assert accepted.status_code == 202, accepted.text
            run = accepted.json()["job_id"]
            done = wait_for_job(api, run)
            assert armed == [jobs / run], done
            observed = json.loads((tmp_path / "checkpoint-save-observed.json").read_text())
            audit = tmp_path / "checkpoint-save-access.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            expected = [] if candidate else ([1, 2] if phase == "normal" else ([1] if phase == "prune_scan" else []))
            assert [e["epoch"] for e in api.get(f"/jobs/{run}/events").json() if e["event"] == "epoch"] == expected
            if phase == "normal":
                assert done["status"] == "succeeded", done
                assert len(done["summary"]["history"]) == 2
                assert done["summary"]["resumed_from_episode"] == 0
                if step:
                    assert done["summary"]["checkpoint_interval_steps"] == 1
                    assert done["summary"]["resumed_from_step"] == 0
                    assert done["summary"]["recovery_granularity"] == "completed_step"
                else:
                    assert "checkpoint_interval_steps" not in done["summary"]
                    assert "resumed_from_step" not in done["summary"]
                    assert done["summary"]["recovery_granularity"] == "completed_episode"
                assert api.get(f"/jobs/{run}/model").status_code == 200
            else:
                assert done["status"] == "failed" and "维护任务卷" in done["error"], done
                assert api.get(f"/jobs/{run}/model").status_code != 200
    if phase == "normal":
        assert all(not Path(p).exists() for p in observed["before"])
    else:
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == value for p, value in observed["before"].items())
    if phase == "prune_scan":
        assert len([p for p in observed["before"] if p.endswith(".pt")]) == 2
    assert hashlib.sha256(data.read_bytes()).hexdigest() == digest
    if candidate:
        assert _hashes(jobs / parent) == parent_before
        assert _hashes(tmp_path / "candidate_data") == new_data_before
