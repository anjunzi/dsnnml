"""Existing analysis HTTP lifecycles must not access protected state directories."""
import hashlib
import json
import os
import sqlite3
from pathlib import Path
from threading import Event

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_temporal_source import trained_source as trained_source
from tests.service.test_managed_report_async import terminal

FAMILIES = [
    ("sensitivity_tasks", "/sensitivity/tasks/"),
    ("benchmark_tasks", "/benchmark/sources/tasks/"),
    ("coverage_lstm_tasks", "/coverage/lstm-runs/tasks/"),
    ("transition_tasks", "/transitions/tasks/"),
    ("transition_dataset_tasks", "/transitions/datasets/tasks/"),
]


@pytest.mark.parametrize("directory,prefix", FAMILIES)
def test_unverifiable_analysis_state_refuses_before_lock_or_database_io(tmp_path, monkeypatch, directory, prefix):
    jobs = tmp_path / "jobs"
    protected = jobs / directory
    protected.mkdir(parents=True)
    marker = protected / ".maintainer-store.json"
    marker.write_text('{"contract":"unverifiable-synthetic-storage"}', encoding="utf-8")
    opened, connected = [], []
    original_open, original_connect = Path.open, sqlite3.connect

    def observe_open(path, *args, **kwargs):
        if path.parent == protected and path.name == "dispatcher.lock":
            opened.append(path)
        return original_open(path, *args, **kwargs)

    def observe_connect(database, *args, **kwargs):
        if Path(database).parent == protected:
            connected.append(database)
        return original_connect(database, *args, **kwargs)

    monkeypatch.setattr(Path, "open", observe_open)
    monkeypatch.setattr(sqlite3, "connect", observe_connect)
    with TestClient(create_app(jobs_dir=jobs)) as api:
        before = api.get("/jobs").json()
        response = api.get(prefix + "unknown")
        assert response.status_code == 503, response.text
        assert response.json()["error"]["code"] == "ANALYSIS_DISPATCHER_UNAVAILABLE"
        assert str(protected) not in response.text
        assert api.post(prefix + "unknown/cancel").status_code == 503
        assert api.get("/jobs").json() == before
    assert not opened and not connected
    assert set(protected.iterdir()) == {marker}


@pytest.mark.parametrize("directory,prefix", FAMILIES)
def test_running_dispatcher_refuses_state_access_after_directory_changes(tmp_path, monkeypatch, directory, prefix):
    jobs = tmp_path / "jobs"
    protected = jobs / directory
    connected = []
    original_connect = sqlite3.connect

    def observe_connect(database, *args, **kwargs):
        if Path(database).parent == protected:
            connected.append(database)
        return original_connect(database, *args, **kwargs)

    with TestClient(create_app(jobs_dir=jobs)) as api:
        assert api.get(prefix + "unknown").status_code == 404
        state = protected / "tasks.sqlite3"
        original = state.read_bytes()
        marker = protected / ".maintainer-store.json"
        marker.write_text('{"contract":"unverifiable-synthetic-storage"}', encoding="utf-8")
        monkeypatch.setattr(sqlite3, "connect", observe_connect)
        for response in (api.get(prefix + "unknown"), api.post(prefix + "unknown/cancel")):
            assert response.status_code == 503, response.text
            assert response.json()["error"]["code"] == "ANALYSIS_DISPATCHER_UNAVAILABLE"
            assert str(protected) not in response.text
    with TestClient(create_app(jobs_dir=jobs)) as api:
        assert api.get(prefix + "unknown").status_code == 503
    assert not connected
    assert state.read_bytes() == original


@pytest.mark.parametrize("window", ["before_commit", "after_commit"])
def test_submission_transaction_change_never_acknowledges_or_replays_work(trained_source, monkeypatch, window):
    source = trained_source
    model = source / "onnx" / "blackbox_step.onnx"
    original_model = model.read_bytes()
    body = dict(model_sha256=hashlib.sha256(original_model).hexdigest(),
        analysis=dict(method="morris", bounds=[[0, 1]] * 24,
                      input_names=[f"x{i}" for i in range(24)], sample_count=2),
        selection=dict(output_index=0, input_units=["1"] * 24, output_name="output0", output_unit="1"),
        idempotency_key="state-transaction-" + window)
    url = f"/sensitivity/sources/{source.name}/tasks"
    directory = source.parent / "sensitivity_tasks"
    marker = directory / ".maintainer-store.json"
    faults = []
    original_connect = sqlite3.connect

    def change_boundary():
        marker.write_text('{"contract":"unverifiable-synthetic-storage"}', encoding="utf-8")
        faults.append(window)

    class Connection(sqlite3.Connection):
        inserted = False

        def execute(self, sql, *args, **kwargs):
            result = super().execute(sql, *args, **kwargs)
            if sql.startswith("INSERT INTO sensitivity_tasks"):
                self.inserted = True
                if window == "before_commit":
                    change_boundary()
            return result

        def commit(self):
            result = super().commit()
            if self.inserted and window == "after_commit":
                change_boundary()
            return result

    def connect(database, *args, **kwargs):
        if Path(database) == directory / "tasks.sqlite3":
            kwargs["factory"] = Connection
        return original_connect(database, *args, **kwargs)

    with TestClient(create_app(jobs_dir=source.parent)) as api:
        assert api.get("/sensitivity/tasks/unknown").status_code == 404
        before = api.get("/jobs").json()
        with monkeypatch.context() as database:
            database.setattr(sqlite3, "connect", connect)
            response = api.post(url, json=body)
            assert response.status_code == 503, response.text
            assert response.json()["error"]["code"] == "ANALYSIS_DISPATCHER_UNAVAILABLE"
            assert "task_id" not in response.json()
            assert api.get("/sensitivity/tasks/unknown").status_code == 503
        assert api.get("/jobs").json() == before
    assert faults == [window]
    # Clear only the synthetic fault, retaining its bytes. This is not a
    # substitute for the maintainer's real fenced-volume release operation.
    (directory / ("synthetic-failed-marker-" + window + ".json")).write_bytes(marker.read_bytes())
    marker.write_text(json.dumps(dict(contract="maintainer-planned-store-v1", store_id="a" * 32,
                                     public_key_sha256="b" * 64)), encoding="utf-8")
    with TestClient(create_app(jobs_dir=source.parent)) as api:
        result = api.post(url, json=body)
        assert result.status_code == 202, result.text
        if window == "after_commit":
            assert result.json()["idempotent_replay"]
            assert result.json()["status"] == "failed"
            assert result.json()["error_code"] == "ANALYSIS_INTERRUPTED"
            assert result.json()["report_id"] is None
        else:
            assert not result.json()["idempotent_replay"]
            assert terminal(api, result.json()["task_id"])["status"] == "succeeded"
        assert api.get("/jobs").json() == before
    assert model.read_bytes() == original_model


def test_published_report_does_not_override_protected_task_state(trained_source, monkeypatch):
    source = trained_source
    model = source / "onnx" / "blackbox_step.onnx"
    original_model = model.read_bytes()
    body = dict(model_sha256=hashlib.sha256(original_model).hexdigest(),
        analysis=dict(method="morris", bounds=[[0, 1]] * 24,
                      input_names=[f"x{i}" for i in range(24)], sample_count=2, seed=17),
        selection=dict(output_index=0, input_units=["1"] * 24, output_name="output0", output_unit="1"),
        idempotency_key="publication-state-fault")
    url = f"/sensitivity/sources/{source.name}/tasks"
    directory = source.parent / "sensitivity_tasks"
    marker = directory / ".maintainer-store.json"
    published, changed = [], Event()
    original_replace = os.replace

    def replace(src, dst, *args, **kwargs):
        result = original_replace(src, dst, *args, **kwargs)
        if Path(dst).parent == source.parent / "sensitivity_reports":
            published.append(Path(dst))
            marker.write_text('{"contract":"unverifiable-synthetic-storage"}', encoding="utf-8")
            changed.set()
        return result

    with monkeypatch.context() as files:
        files.setattr(os, "replace", replace)
        with TestClient(create_app(jobs_dir=source.parent)) as api:
            before = api.get("/jobs").json()
            submitted = api.post(url, json=body)
            assert submitted.status_code == 202, submitted.text
            task_id = submitted.json()["task_id"]
            assert changed.wait(40), "actual analysis did not reach publication"
            assert api.get("/sensitivity/tasks/" + task_id).status_code == 503
            assert api.post("/sensitivity/tasks/" + task_id + "/cancel").status_code == 503
            assert api.get("/jobs").json() == before
    assert len(published) == 1
    original_report = published[0].read_bytes()
    (directory / "synthetic-failed-marker.json").write_bytes(marker.read_bytes())
    marker.write_text(json.dumps(dict(contract="maintainer-planned-store-v1", store_id="a" * 32,
                                     public_key_sha256="b" * 64)), encoding="utf-8")
    with TestClient(create_app(jobs_dir=source.parent)) as api:
        record = api.get("/sensitivity/tasks/" + task_id)
        assert record.status_code == 200, record.text
        assert record.json()["status"] == "failed"
        assert record.json()["error_code"] == "ANALYSIS_INTERRUPTED"
        assert record.json()["report_id"] is None and record.json()["download_url"] is None
        replay = api.post(url, json=body)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"]
        assert replay.json()["task_id"] == task_id and replay.json()["status"] == "failed"
        assert api.get("/jobs").json() == before
    assert model.read_bytes() == original_model
    assert published[0].read_bytes() == original_report


def test_owner_open_fault_closes_handle_before_retry(tmp_path, monkeypatch):
    jobs = tmp_path / "jobs"
    directory = jobs / "sensitivity_tasks"
    marker = directory / ".maintainer-store.json"
    original_open = Path.open
    opened = []

    def open_file(path, *args, **kwargs):
        stream = original_open(path, *args, **kwargs)
        if path == directory / "dispatcher.lock":
            opened.append(stream)
            marker.write_text('{"contract":"unverifiable-synthetic-storage"}', encoding="utf-8")
        return stream

    with TestClient(create_app(jobs_dir=jobs)) as api:
        with monkeypatch.context() as files:
            files.setattr(Path, "open", open_file)
            response = api.get("/sensitivity/tasks/unknown")
        assert response.status_code == 503, response.text
        assert len(opened) == 1 and opened[0].closed
        assert not (directory / "tasks.sqlite3").exists()
        (directory / "synthetic-failed-marker.json").write_bytes(marker.read_bytes())
        marker.write_text(json.dumps(dict(contract="maintainer-planned-store-v1", store_id="a" * 32,
                                         public_key_sha256="b" * 64)), encoding="utf-8")
        assert api.get("/sensitivity/tasks/unknown").status_code == 404
