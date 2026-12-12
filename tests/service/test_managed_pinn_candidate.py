"""Observe real PINN candidate filesystem access through the existing HTTP seam."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_lstm_custom_physics_api import request as custom_request
from tests.service.test_lstm_pinn_candidate_api import body
from tests.service.test_lstm_pinn_candidate_api import request as preset_request
from tests.service.test_lstm_snapshot_api import _submit


@pytest.mark.parametrize("factory", [preset_request, custom_request], ids=["preset", "custom"])
def test_pinn_candidate_refuses_protected_parent_before_opening_recipe(tmp_path, monkeypatch, factory):
    _refuses_recipe(tmp_path, monkeypatch, factory, "parent")


@pytest.mark.parametrize("factory", [preset_request, custom_request], ids=["preset", "custom"])
def test_pinn_candidate_refuses_protected_current_recipe(tmp_path, monkeypatch, factory):
    _refuses_recipe(tmp_path, monkeypatch, factory, "current")


@pytest.mark.parametrize("factory", [preset_request, custom_request], ids=["preset", "custom"])
def test_pinn_candidate_rechecks_earlier_recipe_before_installing_parent(tmp_path, monkeypatch, factory):
    _refuses_recipe(tmp_path, monkeypatch, factory, "late_current")


def _refuses_recipe(tmp_path, monkeypatch, factory, role):
    training = factory(tmp_path)
    candidate = body(tmp_path)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent, _ = _submit(api, training)
    source = jobs / parent
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in source.rglob("*") if p.is_file()}
    start = BaseProcess.start
    faults = []
    protected = []

    def start_process(process, *args, **kwargs):
        if not faults:
            target = source
            if role != "parent":
                candidates = [p for p in jobs.iterdir() if p.is_dir() and p.name != parent
                              and (p / "order.json").is_file()]
                assert len(candidates) == 1
                target = candidates[0]
            recipe = target / "order.json"
            protected.append((recipe, recipe.read_bytes()))
            with (tmp_path / "candidate-read-fault.json").open("x") as stream:
                json.dump(dict(mode="read_close" if role == "late_current" else "audit_read",
                               jobs=str(jobs), target=str(target), parent=parent,
                               trigger=str(source / "lstm/lstm_blackbox.pt" if role == "late_current" else recipe)), stream)
            if role != "late_current":
                with (target / ".maintainer-store.json").open("x") as stream:
                    stream.write('{"contract":"unverifiable-synthetic-storage"}')
            faults.append(1)
        return start(process, *args, **kwargs)

    fixture = Path(__file__).parent / "candidate_read_site"
    with monkeypatch.context() as boundary:
        boundary.setenv("DSNNML_TEST_CANDIDATE_READ_ROOT", str(tmp_path))
        boundary.setenv("PYTHONPATH", str(fixture) + os.pathsep + os.environ.get("PYTHONPATH", ""))
        boundary.setattr(BaseProcess, "start", start_process)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(f"/jobs/{parent}/candidates", json=candidate)
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            terminal = wait_for_job(api, child)
            assert faults == [1] and terminal["status"] == "failed", terminal
            assert "维护任务卷" in terminal["error"], terminal
            assert not [e for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"]
            assert api.get(f"/jobs/{child}/model").status_code != 200
            assert len(api.get("/jobs").json()["jobs"]) == 2
    observed = tmp_path / "protected-file-opens.jsonl"
    assert not observed.exists(), observed.read_text() if observed.exists() else ""
    if role == "late_current":
        assert json.loads((tmp_path / "candidate-read-fault-observed.json").read_text()) == {
            "event": "read_close", "file": str(source / "lstm/lstm_blackbox.pt")}
    assert all(path.read_bytes() == raw for path, raw in protected)
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
