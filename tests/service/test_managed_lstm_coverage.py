"""LSTM coverage must reject protected sources before reading or dispatching."""
import hashlib
import subprocess
import time
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_lstm_coverage_source import training_request
from tests.service.test_lstm_snapshot_api import _submit


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("protected", ["root", "stages", "onnx", "lstm", "data"])
def test_lstm_coverage_rejects_protected_source_in_sync_and_task_api(tmp_path, monkeypatch, family, protected):
    data = tmp_path / "data"
    data.mkdir()
    training, artifact = training_request(data, family)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        job, _ = _submit(api, training)
        body = dict(dataset_sha256=artifact["checksum"][7:], split="train", columns=[0],
                    parameters=dict(bounds=[[80, 120]], input_names=["speed"], input_units=["1"]))
        url = f"/coverage/lstm-runs/{job}"
        normal = api.post(url + "/evaluate", json=body)
        assert normal.status_code == 200, normal.text
        root = jobs / job
        directory = {"root": root, "stages": root / "stages", "onnx": root / "onnx",
                     "lstm": root / "lstm", "data": data}[protected]
        original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in directory.rglob("*") if p.is_file()}
        assert original
        with (directory / ".maintainer-store.json").open("x") as stream:
            stream.write('{"contract":"unverifiable-synthetic-storage"}')
        before = api.get("/jobs").json()
        original_open, original_popen = Path.open, subprocess.Popen
        reads, launches = [], []

        def observe(path, *args, **kwargs):
            mode = args[0] if args else kwargs.get("mode", "r")
            if "r" in mode and path in original:
                reads.append(str(path.relative_to(directory)))
            return original_open(path, *args, **kwargs)

        def launch(*args, **kwargs):
            launches.append(1)
            return original_popen(*args, **kwargs)

        with monkeypatch.context() as files:
            files.setattr(Path, "open", observe)
            files.setattr(subprocess, "Popen", launch)
            rejected = api.post(url + "/reports", json=body)
            task = api.post(url + "/tasks", json={**body, "idempotency_key": "protected-source"})
        for response in (rejected, task):
            assert response.status_code == 409, response.text
            assert response.json()["error"]["code"] == "COVERAGE_LSTM_SOURCE_INVALID"
            assert "report_id" not in response.json() and "task_id" not in response.json()
        assert reads == [] and launches == [], (reads, launches)
        assert api.get("/jobs").json() == before
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("mode", ["sync", "async"])
def test_lstm_source_change_at_recheck_or_after_admission_never_publishes(tmp_path, monkeypatch, family, mode):
    data = tmp_path / "data"
    data.mkdir()
    training, artifact = training_request(data, family)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        job, _ = _submit(api, training)
        body = dict(dataset_sha256=artifact["checksum"][7:], split="train", columns=[0],
                    parameters=dict(bounds=[[80, 120]], input_names=["speed"], input_units=["1"]))
        url = f"/coverage/lstm-runs/{job}"
        target = data / "windows.parquet"
        original = target.read_bytes()
        before = api.get("/jobs").json()
        original_open, original_popen = Path.open, subprocess.Popen
        reads, launches = [], []

        def observe(path, *args, **kwargs):
            mode = args[0] if args else kwargs.get("mode", "r")
            if path == target and mode == "rb":
                reads.append(1)
                if len(reads) == 2:
                    with original_open(data / ".maintainer-store.json", "x") as stream:
                        stream.write('{"contract":"unverifiable-synthetic-storage"}')
            return original_open(path, *args, **kwargs)

        def launch(*args, **kwargs):
            launches.append(1)
            return original_popen(*args, **kwargs)

        with monkeypatch.context() as files:
            files.setattr(Path, "open", observe)
            files.setattr(subprocess, "Popen", launch)
            if mode == "sync":
                result = api.post(url + "/reports", json=body)
                assert result.status_code == 409, result.text
                assert result.json()["error"]["code"] == "COVERAGE_LSTM_SOURCE_INVALID"
                assert "report_id" not in result.json()
            else:
                value = {**body, "idempotency_key": "changes-after-admission"}
                accepted = api.post(url + "/tasks", json=value)
                assert accepted.status_code == 202, accepted.text
                task_id = accepted.json()["task_id"]
                task_url = "/coverage/lstm-runs/tasks/" + task_id
                deadline = time.monotonic() + 40
                while time.monotonic() < deadline:
                    state = api.get(task_url).json()
                    if state["status"] in ("succeeded", "failed", "canceled"):
                        break
                    time.sleep(.05)
                assert state["status"] == "failed", state
                assert state["error_code"] == "ANALYSIS_FAILED"
                assert state["report_id"] is None and state["download_url"] is None
        assert len(reads) == 2
        assert len(launches) == (1 if mode == "sync" else 0)
        assert api.get("/jobs").json() == before
    if mode == "async":
        with TestClient(create_app(jobs_dir=jobs)) as api:
            assert api.get(task_url).json()["status"] == "failed"
            replay = api.post(url + "/tasks", json=value)
            assert replay.status_code == 202, replay.text
            assert replay.json()["idempotent_replay"] and replay.json()["task_id"] == task_id
            assert replay.json()["status"] == "failed" and replay.json()["report_id"] is None
            assert api.get("/jobs").json() == before
    assert target.read_bytes() == original
