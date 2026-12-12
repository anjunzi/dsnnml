"""Actual fixed-field HTTP recovery refuses newly protected GNN sources."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.supervised_checkpoint_fault import configure
from tests.service.supervised_checkpoint_fault import runner as supervised_runner
from tests.service.test_gnn_candidate_api import body as candidate_body
from tests.service.test_gnn_designed_chain import request as designed_request
from tests.service.test_gnn_snapshot_api import request


def test_gnn_retry_rechecks_source_after_native_loader_closes(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch)


def test_gnn_candidate_retry_rechecks_source_after_native_loader_closes(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, candidate=True)


@pytest.mark.parametrize("candidate", [False, True])
def test_gnn_unprotected_ordinary_and_candidate_source(tmp_path, monkeypatch, candidate):
    _execute(tmp_path, monkeypatch, candidate=candidate, protect=False)


@pytest.mark.parametrize("family", ["physics", "sage", "gat"])
@pytest.mark.parametrize("candidate", [False, True])
@pytest.mark.parametrize("protect", [False, True])
def test_gnn_family_protected_and_normal_epoch_recovery(tmp_path, monkeypatch, family, candidate, protect):
    _execute(tmp_path, monkeypatch, family=family, candidate=candidate, protect=protect)


@pytest.mark.parametrize("family", ["preset", "physics", "sage", "gat"])
@pytest.mark.parametrize("protect", [False, True])
def test_gnn_candidate_protected_and_normal_batch_recovery(tmp_path, monkeypatch, family, protect):
    _execute(tmp_path, monkeypatch, family=family, candidate=True, batch=True, protect=protect)


def _execute(tmp_path, monkeypatch, *, protect=True, candidate=False, batch=False, family="preset"):
    factory = designed_request if family in {"sage", "gat"} else request
    body = factory(tmp_path, pinn=family == "physics", aggregator="gat" if family in {"physics", "gat"} else "sage")
    body["initialization_policy"] = "fresh"
    jobs, control = tmp_path / "jobs", tmp_path / "node-fault.json"
    parent, original = "", {}
    if candidate:
        network = next(n for n in body["recipe_snapshot"]["nodes"] if n["component"] == "GNNTopologyModel")
        network["parameters"]["epochs"] = 1
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post("/production-orders", json=body)
            assert accepted.status_code == 202, accepted.text
            parent = accepted.json()["job_id"]
            done = wait_for_job(api, parent)
            assert done["status"] == "succeeded", done
        original.update({p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (jobs / parent).rglob("*") if p.is_file()})
        body = candidate_body(tmp_path)
        body["device"] = "cpu"
        if batch:
            body["gnn_checkpoint_interval_batches"] = 1
        data = tmp_path / "candidate-data.npz"
        original[data] = hashlib.sha256(data.read_bytes()).hexdigest()
    configure(control, mode="batch", epoch=0 if batch else 1, batches=1 if batch else 0,
              fatal=True, message="synthetic GNN progress saved")
    with TestClient(create_app(jobs_dir=jobs, runner=supervised_runner(control))) as api:
        accepted = api.post(f"/jobs/{parent}/candidates" if candidate else "/production-orders", json=body)
        assert accepted.status_code == 202, accepted.text
        source = accepted.json()["job_id"]
        done = wait_for_job(api, source)
        assert done["status"] == "failed" and "GNN progress saved" in done["error"], done
    source_root = jobs / source
    original.update({p: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_root.rglob("*") if p.is_file()})
    data = tmp_path / "field.npz"
    original[data] = hashlib.sha256(data.read_bytes()).hexdigest()
    payload, = (source_root / "checkpoints/in_progress").glob("*.pt")
    start, armed = BaseProcess.start, []

    def launch(process, *args, **kwargs):
        for workspace in jobs.iterdir():
            if not workspace.is_dir() or workspace.name in {parent, source} or not (workspace / "order.json").is_file():
                continue
            stages = [json.loads(p.read_text()) for p in (workspace / "stages").glob("*.json")]
            if not armed and any(s["component"] == "GNNTopologyModel" and s["status"] == "running" for s in stages):
                with (tmp_path / "load-close-fault.json").open("x") as stream:
                    json.dump(dict(target=str(payload), protect=protect), stream)
                armed.append(workspace)
                with monkeypatch.context() as environment:
                    environment.setenv("DSNNML_TEST_LOAD_CLOSE_ROOT", str(tmp_path))
                    environment.setenv("PYTHONPATH", str(Path(__file__).parent / "checkpoint_load_close_site")
                                       + os.pathsep + os.environ.get("PYTHONPATH", ""))
                    return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", launch)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(f"/jobs/{source}/retry", json={})
            assert accepted.status_code == 202, accepted.text
            target = accepted.json()["job_id"]
            done = wait_for_job(api, target)
            assert armed == [jobs / target], done
            stages = api.get(f"/jobs/{target}/stages").json()
            gnn = next(s for s in stages if s["component"] == "GNNTopologyModel")
            assert gnn["execution_runtime"]["executor"] == "node_process"
            observed = json.loads((tmp_path / "load-close-observed.json").read_text())
            assert observed["file"] == str(payload) and observed["read_calls"] > 0 and observed["stream_closed"]
            assert not (tmp_path / "protected-file-opens.jsonl").exists()
            assert observed["protected"] is protect
            if protect:
                assert done["status"] == "failed" and "维护任务卷" in done["error"], done
                assert not [e for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
                assert not list((jobs / target / "checkpoints/in_progress").glob("*.pt"))
                assert api.get(f"/jobs/{target}/model").status_code != 200
            else:
                assert done["status"] == "succeeded", done
                assert done["summary"]["resumed_from_epoch"] == (0 if batch else 1), done
                assert done["summary"]["resume_source_job_id"] == source, done
                if batch:
                    assert done["summary"]["resumed_from_batch"] == 1, done
                if candidate:
                    assert done["summary"]["incremental"]["parent_job_id"] == parent, done
                    assert done["summary"]["incremental"]["pod_policy"] == "frozen_parent_basis_and_mean", done
                assert api.get(f"/jobs/{target}/card").status_code == 200
                assert api.get(f"/jobs/{target}/model").status_code == 200
            assert any(s["component"] == "PODReducer" and s["status"] == "succeeded" for s in stages)
            assert any(s["component"] == "PODDecoder" and s["status"] == "succeeded" for s in stages) is not protect
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
