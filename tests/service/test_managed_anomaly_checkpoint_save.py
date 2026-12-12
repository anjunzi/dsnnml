"""Anomaly HTTP saves refuse newly protected progress and retain its bytes."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_anomaly_api import _dataset, _request
from tests.service.test_anomaly_candidate_api import _artifact, _hashes
from tests.service.test_transformer_designed_chain import request as designed_request


def test_anomaly_save_refuses_protection_after_payload_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="payload_close")


@pytest.mark.parametrize("phase", ["payload_published", "manifest_close", "prune_scan", "normal"])
def test_anomaly_save_boundaries_and_normal_delivery(tmp_path, monkeypatch, phase):
    _execute(tmp_path, monkeypatch, phase=phase)


@pytest.mark.parametrize("phase", ["payload_close", "normal"])
@pytest.mark.parametrize("batch,custom", [(True, False), (False, True)])
def test_anomaly_batch_and_custom_save(tmp_path, monkeypatch, phase, batch, custom):
    _execute(tmp_path, monkeypatch, phase=phase, batch=batch, custom=custom)


@pytest.mark.parametrize("phase", ["payload_close", "normal"])
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("custom", [False, True])
def test_anomaly_candidate_save_preserves_parent(tmp_path, monkeypatch, phase, batch, custom):
    _execute(tmp_path, monkeypatch, phase=phase, batch=batch, custom=custom, candidate=True)


def _execute(tmp_path, monkeypatch, *, phase, batch=False, custom=False, candidate=False):
    data = tmp_path / "windows.npz"
    _dataset(data)
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    body = (designed_request if custom else _request)(data)
    body["initialization_policy"] = "fresh"
    body["data_bindings"]["detector.training_data"].update(checksum="sha256:" + digest, version="synthetic-v1")
    parameters = body["recipe_snapshot"]["nodes"][0]["parameters"]
    if batch:
        parameters["checkpoint_interval_batches"] = 1
    jobs = tmp_path / "jobs"
    parent, parent_before, extra_data = None, None, {}
    endpoint = "/production-orders"
    if candidate:
        parameters["epochs"] = 1
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(endpoint, json=body)
            assert accepted.status_code == 202, accepted.text
            parent = accepted.json()["job_id"]
            done = wait_for_job(api, parent)
            assert done["status"] == "succeeded", done
        parent_before = _hashes(jobs / parent)
        new_data = tmp_path / "candidate.npz"
        body = dict(artifact=_artifact(new_data, .1), device="cpu", reason="protected candidate progress",
                    epochs=2, batch_size=4, lr=.0001, seed=42)
        extra_data[new_data] = hashlib.sha256(new_data.read_bytes()).hexdigest()
        endpoint = f"/jobs/{parent}/candidates"
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        for workspace in jobs.iterdir() if jobs.exists() else []:
            if not workspace.is_dir() or workspace.name == parent or not (workspace / "order.json").is_file():
                continue
            stages = [json.loads(p.read_text()) for p in (workspace / "stages").glob("*.json")]
            if not armed and any(s["component"] == "TransformerAnomalyDetector" and s["status"] == "running" for s in stages):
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
            accepted = api.post(endpoint, json=body)
            assert accepted.status_code == 202, accepted.text
            run = accepted.json()["job_id"]
            done = wait_for_job(api, run)
            assert armed == [jobs / run], done
            observed = json.loads((tmp_path / "checkpoint-save-observed.json").read_text())
            audit = tmp_path / "checkpoint-save-access.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            expected = [1, 2] if phase == "normal" else ([1] if phase == "prune_scan" else [])
            events = api.get(f"/jobs/{run}/events").json()
            assert [e["epoch"] for e in events if e["event"] == "epoch"] == expected
            started = next(e for e in events if e["event"] == "run_start")
            assert ("resumed_from_batch" in started) is batch
            if batch:
                assert started["resumed_from_batch"] == 0
            if phase == "normal":
                assert done["status"] == "succeeded", done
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
    if parent is not None:
        assert _hashes(jobs / parent) == parent_before
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == value for p, value in extra_data.items())
