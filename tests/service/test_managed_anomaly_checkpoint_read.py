"""Anomaly production/retry checks protected sources using actual node workers."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.supervised_checkpoint_fault import configure
from tests.service.supervised_checkpoint_fault import runner as supervised_runner
from tests.service.test_anomaly_api import _dataset, _request
from tests.service.test_anomaly_candidate_api import _artifact
from tests.service.test_sac_step_reopen import terminal
from tests.service.test_transformer_designed_chain import request as designed_request


def test_anomaly_retry_refuses_source_protected_after_loader_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch)


@pytest.mark.parametrize("custom,batch,protect", [
    (False, False, False), (False, True, False), (False, True, True),
    (True, False, False), (True, False, True), (True, True, False), (True, True, True),
])
def test_anomaly_ordinary_epoch_batch_and_custom_source(tmp_path, monkeypatch, custom, batch, protect):
    _execute(tmp_path, monkeypatch, custom=custom, batch=batch, protect=protect)


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("protect", [False, True])
def test_anomaly_candidate_epoch_and_batch_preserve_parent(tmp_path, monkeypatch, custom, batch, protect):
    _execute(tmp_path, monkeypatch, custom=custom, batch=batch, protect=protect, candidate=True)


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("protect", [False, True])
def test_anomaly_global_source_protected_and_normal(tmp_path, monkeypatch, custom, protect):
    _execute(tmp_path, monkeypatch, custom=custom, protect=protect, global_lookup=True)


@pytest.mark.parametrize("phase,protect", [("index_rows", True), ("index_identity", True), ("index_rows", False)])
def test_anomaly_global_index_protection_and_original_stale_policy(tmp_path, monkeypatch, phase, protect):
    _execute(tmp_path, monkeypatch, phase=phase, protect=protect, global_lookup=True)


def _execute(tmp_path, monkeypatch, *, global_lookup=False, protect=True, phase="loader_close",
             custom=False, batch=False, candidate=False):
    data = tmp_path / "windows.npz"
    _dataset(data)
    request = (designed_request if custom else _request)(data)
    request.update(device="cpu", initialization_policy="runtime_policy")
    parameters = request["recipe_snapshot"]["nodes"][0]["parameters"]
    if batch:
        parameters["checkpoint_interval_batches"] = 1
    jobs, control = tmp_path / "jobs", tmp_path / "node-fault.json"
    parent, original = "", {}
    endpoint = "/production-orders"
    if candidate:
        parameters["epochs"] = 1
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(endpoint, json=request)
            assert accepted.status_code == 202, accepted.text
            parent = accepted.json()["job_id"]
            done = terminal(api, parent)
            assert done["status"] == "succeeded", done
        original.update({p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (jobs / parent).rglob("*") if p.is_file()})
        new_data = tmp_path / "candidate.npz"
        request = dict(artifact=_artifact(new_data, .1), device="cpu", reason="protected candidate source",
                       epochs=2, batch_size=4, lr=.0001, seed=42)
        original[new_data] = hashlib.sha256(new_data.read_bytes()).hexdigest()
        endpoint = f"/jobs/{parent}/candidates"
    configure(control, mode="batch", epoch=0 if batch else 1, batches=1 if batch else 0,
              fatal=True, message="synthetic anomaly progress saved")
    with TestClient(create_app(jobs_dir=jobs, runner=supervised_runner(control))) as api:
        accepted = api.post(endpoint, json=request)
        assert accepted.status_code == 202, accepted.text
        source = accepted.json()["job_id"]
        done = terminal(api, source)
        assert done["status"] == "failed" and "anomaly progress saved" in done["error"], done
    source_root = jobs / source
    original.update({p: hashlib.sha256(p.read_bytes()).hexdigest() for p in source_root.rglob("*") if p.is_file()})
    original[data] = hashlib.sha256(data.read_bytes()).hexdigest()
    payload, = (source_root / "checkpoints/in_progress").glob("*.pt")
    start, armed = BaseProcess.start, []

    def launch(process, *args, **kwargs):
        for workspace in jobs.iterdir():
            if not workspace.is_dir() or workspace.name in {source, parent} or not (workspace / "order.json").is_file():
                continue
            stages = [json.loads(p.read_text()) for p in (workspace / "stages").glob("*.json")]
            if not armed and any(s["component"] == "TransformerAnomalyDetector" and s["status"] == "running" for s in stages):
                config = "load-close-fault.json" if phase == "loader_close" else "index-read-fault.json"
                with (tmp_path / config).open("x") as stream:
                    json.dump(dict(target=str(payload), protect=protect, phase=phase,
                                   index=str(jobs / "checkpoint_index.sqlite3")), stream)
                armed.append(workspace)
                with monkeypatch.context() as environment:
                    variable, site = (("DSNNML_TEST_LOAD_CLOSE_ROOT", "checkpoint_load_close_site") if phase == "loader_close"
                                      else ("DSNNML_TEST_INDEX_READ_ROOT", "checkpoint_index_read_site"))
                    environment.setenv(variable, str(tmp_path))
                    environment.setenv("PYTHONPATH", str(Path(__file__).parent / site)
                                       + os.pathsep + os.environ.get("PYTHONPATH", ""))
                    return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", launch)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = (api.post("/production-orders", json=request) if global_lookup
                        else api.post(f"/jobs/{source}/retry", json={}))
            assert accepted.status_code == 202, accepted.text
            target = accepted.json()["job_id"]
            done = terminal(api, target)
            assert armed == [jobs / target], done
            assert api.get(f"/jobs/{target}/stages").json()[0]["execution_runtime"]["executor"] == "node_process"
            if phase == "loader_close":
                observed = json.loads((tmp_path / "load-close-observed.json").read_text())
                assert observed["file"] == str(payload) and observed["read_calls"] > 0 and observed["stream_closed"]
                assert not (tmp_path / "protected-file-opens.jsonl").exists()
            else:
                observed = json.loads((tmp_path / "index-read-observed.json").read_text())
                assert observed["source"] == source
                audit = tmp_path / "protected-index-writes.jsonl"
                assert not audit.exists(), audit.read_text() if audit.exists() else ""
            assert observed["protected"] is protect
            if protect:
                assert done["status"] == "failed" and "维护任务卷" in done["error"], done
                assert not [e for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
                assert not list((jobs / target / "checkpoints/in_progress").glob("*.pt"))
                assert api.get(f"/jobs/{target}/model").status_code != 200
            else:
                assert done["status"] == "succeeded", done
                restored = phase == "loader_close"
                expected_epoch = 1 if restored and not batch else 0
                assert done["summary"]["resumed_from_epoch"] == expected_epoch, done
                assert (done["summary"].get("resume_source_job_id") or "") == (source if restored else ""), done
                if batch:
                    assert done["summary"]["resumed_from_batch"] == 1, done
                if candidate:
                    assert done["summary"]["incremental"]["parent_job_id"] == parent, done
                assert api.get(f"/jobs/{target}/card").status_code == 200
                assert api.get(f"/jobs/{target}/model").status_code == 200
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
