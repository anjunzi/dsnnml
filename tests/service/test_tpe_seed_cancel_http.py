"""Real HTTP/SQLite queued cancellation; no numerical recovery claim."""

import os
from threading import Event

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.tpe_manager import TPERuntimeUnavailable, enqueue_registered_seeded_retry
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_queue import pending_child


@pytest.mark.skipif(os.name != "nt", reason="Actual admission requires Windows owned processes")
def test_queued_seeded_child_http_cancel_preserves_source_and_refuses_retry(tmp_path, monkeypatch):
    repository, child = pending_child(tmp_path, materialize=False)
    # The queue-only fixture omits HTTP registration metadata; supply it before
    # admission, not by weakening the response model or production validator.
    repository.upsert_run({**repository.get_run(child.name), "submitted_at": "2026-10-19T00:00:00+00:00"})
    ancestor = repository.get_run_with_order("run")
    files = _files(tmp_path / "run")
    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_seeded_retry_enabled=True)
    with TestClient(app) as client:
        manager = app.state.manager
        entered, release = Event(), Event()
        original = manager._run

        def wait_before_queue_start(*args):
            entered.set()
            assert release.wait(20), "HTTP cancellation did not release queued worker"
            return original(*args)

        monkeypatch.setattr(manager, "_run", wait_before_queue_start)
        enqueue_registered_seeded_retry(manager, child.name)
        assert entered.wait(20)
        with manager._lock:
            future = manager._futures[child.name]
        assert client.get("/jobs/" + child.name).json()["status"] == "pending"
        try:
            canceled = client.post("/jobs/" + child.name + "/cancel", json={"reason": "stop queued child"})
        finally:
            release.set()
        future.result(timeout=20)
        assert canceled.status_code == 200, canceled.text
        assert canceled.json()["status"] == "canceled"
        assert client.get("/jobs/" + child.name).json()["status"] == "canceled"
        assert client.post("/jobs/" + child.name + "/cancel", json={"reason": "repeat"}).status_code == 409
        rejected = client.post("/cnn/tpe/seeded/jobs/" + child.name + "/retry",
                               json={"idempotency_key": "must-not-recover-cancel"})
        assert rejected.status_code == 409, rejected.text
        assert len(repository.list_runs()) == 2
        assert not app.state.manager._futures and not app.state.manager._cancel_tokens
        assert not (child / "tpe").exists()
        assert repository.get_run_with_order("run") == ancestor
        assert _files(tmp_path / "run") == files


@pytest.mark.skipif(os.name == "nt", reason="Actual non-Windows admission refusal")
def test_nonwindows_seeded_enqueue_refuses_without_writes(tmp_path, monkeypatch):
    repository, child = pending_child(tmp_path, materialize=False)
    before = repository.get_run_with_order(child.name)
    ancestor = repository.get_run_with_order("run")
    files = _files(tmp_path / "run")
    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[tmp_path], tpe_seeded_retry_enabled=True)
    with TestClient(app):
        manager = app.state.manager
        directories = {path.name for path in tmp_path.iterdir() if path.is_dir()}

        def forbidden(*args, **kwargs):
            pytest.fail("unsupported platform reached dependencies or dispatch")

        monkeypatch.setattr("dsnnml.service.tpe_manager._dependency_versions", forbidden)
        monkeypatch.setattr(manager._pool, "submit", forbidden)
        with pytest.raises(TPERuntimeUnavailable, match="Windows thread manager"):
            enqueue_registered_seeded_retry(manager, child.name)
        assert repository.get_run_with_order(child.name) == before
        assert repository.get_run_with_order("run") == ancestor
        assert _files(tmp_path / "run") == files
        assert not child.exists()
        assert {path.name for path in tmp_path.iterdir() if path.is_dir()} == directories
        assert not manager._jobs and not manager._futures and not manager._cancel_tokens
