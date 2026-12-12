"""Actual GNN candidate saves preserve protected bytes and frozen parent."""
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
from tests.service.test_gnn_candidate_api import body as candidate_body
from tests.service.test_gnn_candidate_api import hashes
from tests.service.test_gnn_designed_chain import request as designed_request
from tests.service.test_gnn_snapshot_api import request


def test_gnn_candidate_save_refuses_payload_close_protection(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="payload_close")


@pytest.mark.parametrize("phase", ["payload_published", "manifest_close", "prune_scan", "normal"])
def test_gnn_candidate_save_boundaries_and_normal_delivery(tmp_path, monkeypatch, phase):
    _execute(tmp_path, monkeypatch, phase=phase)


@pytest.mark.parametrize("phase", ["payload_close", "normal"])
def test_gnn_candidate_batch_save_and_normal_delivery(tmp_path, monkeypatch, phase):
    _execute(tmp_path, monkeypatch, phase=phase, batch=True)


@pytest.mark.parametrize("family", ["physics", "sage", "gat"])
@pytest.mark.parametrize("phase", ["payload_close", "normal"])
def test_gnn_candidate_family_save_and_normal_delivery(tmp_path, monkeypatch, phase, family):
    _execute(tmp_path, monkeypatch, phase=phase, family=family)


def _execute(tmp_path, monkeypatch, *, phase, batch=False, family="preset"):
    jobs = tmp_path / "jobs"
    factory = designed_request if family in {"sage", "gat"} else request
    original = factory(tmp_path, pinn=family == "physics", aggregator="gat" if family in {"physics", "gat"} else "sage")
    original["initialization_policy"] = "fresh"
    next(n for n in original["recipe_snapshot"]["nodes"] if n["component"] == "GNNTopologyModel")["parameters"]["epochs"] = 1
    with TestClient(create_app(jobs_dir=jobs)) as api:
        response = api.post("/production-orders", json=original)
        assert response.status_code == 202, response.text
        parent = response.json()["job_id"]
        done = wait_for_job(api, parent)
        assert done["status"] == "succeeded", done
    parent_before = hashes(jobs / parent)
    body = candidate_body(tmp_path)
    body["device"] = "cpu"
    if batch:
        body["gnn_checkpoint_interval_batches"] = 1
    inputs = [tmp_path / "field.npz", ArtifactRef.from_value(body["artifact"]).local_path()]
    input_before = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in inputs}
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        workspaces = [p for p in jobs.iterdir() if p.is_dir() and p.name != parent and (p / "order.json").is_file()]
        for workspace in workspaces:
            stages = [json.loads(p.read_text()) for p in (workspace / "stages").glob("*.json")]
            if not armed and any(s["component"] == "GNNTopologyModel" and s["status"] == "running" for s in stages):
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
            accepted = api.post(f"/jobs/{parent}/candidates", json=body)
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            done = wait_for_job(api, child)
            assert armed == [jobs / child], done
            observed = json.loads((tmp_path / "checkpoint-save-observed.json").read_text())
            audit = tmp_path / "checkpoint-save-access.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            expected = [1, 2] if phase == "normal" else ([1] if phase == "prune_scan" else [])
            assert [e["epoch"] for e in api.get(f"/jobs/{child}/events").json() if e["event"] == "epoch"] == expected
            if phase == "normal":
                assert done["status"] == "succeeded", done
                assert api.get(f"/jobs/{child}/model").status_code == 200
            else:
                assert done["status"] == "failed" and "维护任务卷" in done["error"], done
                assert api.get(f"/jobs/{child}/model").status_code != 200
            stages = api.get(f"/jobs/{child}/stages").json()
            assert any(s["component"] == "PODReducer" and s["status"] == "succeeded" for s in stages)
            assert any(s["component"] == "PODDecoder" and s["status"] == "succeeded" for s in stages) == (phase == "normal")
    assert hashes(jobs / parent) == parent_before
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in input_before.items())
    if phase == "normal":
        assert all(not Path(p).exists() for p in observed["before"])
    else:
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == digest for p, digest in observed["before"].items())
    if phase == "prune_scan":
        assert len([p for p in observed["before"] if p.endswith(".pt")]) == 2
