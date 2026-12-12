"""CNN production saves refuse maintenance protection without losing bytes."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_cnn_api import _dataset, _request
from tests.service.test_cnn_design import apply_definition


def test_cnn_save_refuses_protection_after_payload_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="payload_close")


@pytest.mark.parametrize("phase", ["payload_published", "manifest_close", "prune_scan", "normal"])
def test_cnn_save_boundaries_and_normal_delivery(tmp_path, monkeypatch, phase):
    _execute(tmp_path, monkeypatch, phase=phase)


@pytest.mark.parametrize("phase", ["payload_close", "normal"])
def test_cnn_batch_save_protection_and_normal_delivery(tmp_path, monkeypatch, phase):
    _execute(tmp_path, monkeypatch, phase=phase, batch=True)


@pytest.mark.parametrize("phase", ["payload_close", "normal"])
def test_designed_cnn_save_protection_and_normal_delivery(tmp_path, monkeypatch, phase):
    _execute(tmp_path, monkeypatch, phase=phase, custom=True)


def _execute(tmp_path, monkeypatch, *, phase, batch=False, custom=False):
    data = tmp_path / "grids.npz"
    _dataset(data)
    digest = hashlib.sha256(data.read_bytes()).hexdigest()
    body = _request(data)
    body["initialization_policy"] = "fresh"
    body["data_bindings"]["cnn.training_data"]["checksum"] = "sha256:" + digest
    parameters = body["recipe_snapshot"]["nodes"][0]["parameters"]
    if batch:
        parameters["checkpoint_interval_batches"] = 1
    if custom:
        apply_definition(parameters)
    jobs = tmp_path / "jobs"
    start, armed = BaseProcess.start, []

    def start_process(process, *args, **kwargs):
        if not armed:
            workspace, = [p for p in jobs.iterdir() if p.is_dir() and (p / "order.json").is_file()]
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
            accepted = api.post("/production-orders", json=body)
            assert accepted.status_code == 202, accepted.text
            run = accepted.json()["job_id"]
            done = wait_for_job(api, run)
            assert armed == [jobs / run]
            observed = json.loads((tmp_path / "checkpoint-save-observed.json").read_text())
            audit = tmp_path / "checkpoint-save-access.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            expected = [1, 2] if phase == "normal" else ([1] if phase == "prune_scan" else [])
            assert [e["epoch"] for e in api.get(f"/jobs/{run}/events").json() if e["event"] == "epoch"] == expected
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
