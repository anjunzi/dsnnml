"""LSTM HTTP progress writes obey protection without changing training policy."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.lstm_acceptance_support import snapshot_request


def test_lstm_save_refuses_protection_after_payload_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="payload_close")


@pytest.mark.parametrize("phase", ["payload_published", "manifest_close", "prune_scan", "normal",
                                   "training_finished", "training_finished_normal"])
def test_lstm_save_boundaries_and_normal_delivery(tmp_path, monkeypatch, phase):
    _execute(tmp_path, monkeypatch, phase=phase)


def _execute(tmp_path, monkeypatch, *, phase):
    normal = phase in {"normal", "training_finished_normal"}
    request = snapshot_request(tmp_path, seed=19)
    request.update(device="cpu", initialization_policy="fresh")
    request["recipe_snapshot"]["nodes"][0]["parameters"].update(hidden_dims=[4], seq_len=2)
    source = tmp_path / "windows.parquet"
    data_digest = hashlib.sha256(source.read_bytes()).hexdigest()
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
            accepted = api.post("/production-orders", json=request)
            assert accepted.status_code == 202, accepted.text
            run = accepted.json()["job_id"]
            done = wait_for_job(api, run)
            assert armed == [jobs / run]
            observed = json.loads((tmp_path / "checkpoint-save-observed.json").read_text())
            audit = tmp_path / "checkpoint-save-access.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            expected_epochs = [1] if phase in {"payload_close", "payload_published", "manifest_close"} else [1, 2]
            assert [e["epoch"] for e in api.get(f"/jobs/{run}/events").json() if e["event"] == "epoch"] == expected_epochs
            if normal:
                assert done["status"] == "succeeded", done
                assert api.get(f"/jobs/{run}/model").status_code == 200
            else:
                assert done["status"] == "failed" and "维护任务卷" in done["error"], done
                assert api.get(f"/jobs/{run}/model").status_code != 200
    if normal:
        assert all(not Path(path).exists() for path in observed["before"])
    else:
        assert all(hashlib.sha256(Path(path).read_bytes()).hexdigest() == digest
                   for path, digest in observed["before"].items())
        assert not any((jobs / run / "onnx").glob("*.onnx"))
    assert hashlib.sha256(source.read_bytes()).hexdigest() == data_digest
    if phase == "prune_scan":
        assert len([path for path in observed["before"] if path.endswith(".pt")]) == 2
