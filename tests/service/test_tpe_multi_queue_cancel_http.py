"""HTTP vector queue cancellation and refusal; no numerical approval."""

import os
from threading import Event

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.tpe_manager import enqueue_registered_multi_retry
from dsnnml.service.tpe_queue import prepare_queued_multi_retry
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_manager import _attach
from tests.service.test_tpe_multi_retry_queue import pending_child


@pytest.mark.parametrize("fault", ["root", "parent", "workspace", "missing"])
def test_http_cancel_refuses_changed_vector_queue_without_mutation(tmp_path, fault):
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app, raise_server_exceptions=False) as client:
        repo, root = pending_child(tmp_path, generation=3, materialize=False)
        run = {**repo.get_run(root.name), "submitted_at": "2026-10-24T00:00:00+08:00"}
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
        prepare_queued_multi_retry(repo, tmp_path, root.name)
        manager = app.state.manager
        _attach(manager, repo, root)
        token = manager._cancel_tokens[root.name]
        future = manager._futures[root.name]
        if fault in {"root", "parent"}:
            key = "run" if fault == "root" else run["source_job_id"]
            with repo._connect() as connection:
                repo._upsert_run(connection, {**repo.get_run(key), "changed": True})
        elif fault == "workspace":
            (root / "queue-workspace.json").write_bytes(b"{}")
        else:
            (root / "queue-workspace.json").unlink()
        records, files = repo.list_runs(), _files(root)
        with pytest.raises(ValueError, match="vector queue preparation"):
            manager.cancel(root.name, reason="stop")
        assert repo.list_runs() == records and _files(root) == files
        assert not token.is_requested and not future.done()
        response = client.post("/jobs/" + root.name + "/cancel", json={"reason": "stop"})
        assert response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "TPE_CANCELLATION_UNVERIFIED"
        assert response.json()["error"]["retryable"] is False
        assert response.json()["error"]["location"] == {"field": "job_id"}
        assert response.json()["error"]["details"] == {"job_id": root.name}
        assert str(tmp_path) not in response.text
        assert repo.list_runs() == records and _files(root) == files
        assert not token.is_requested and not future.done()
        assert manager._jobs[root.name] == run


@pytest.mark.skipif(os.name != "nt", reason="Actual queue admission requires Windows owned processes")
@pytest.mark.parametrize("generation", [2, 3])
def test_actual_vector_queue_http_cancel_before_dispatch(tmp_path, monkeypatch, generation):
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        repo, root = pending_child(tmp_path, generation=generation, materialize=False)
        with repo._connect() as connection:
            repo._upsert_run(connection, {**repo.get_run(root.name), "submitted_at": "2026-10-24T00:00:00+08:00"})
        ancestors = [record for record in repo.list_runs() if record["job_id"] != root.name]
        files = {record["job_id"]: _files(tmp_path / record["job_id"]) for record in ancestors}
        manager = app.state.manager
        entered, release = Event(), Event()
        original = manager._run

        def paused(*args):
            entered.set()
            assert release.wait(20), "HTTP queued cancellation did not release worker"
            return original(*args)

        monkeypatch.setattr(manager, "_run", paused)
        try:
            enqueue_registered_multi_retry(manager, root.name)
            assert entered.wait(20)
            with manager._lock:
                future = manager._futures[root.name]
            response = client.post("/jobs/" + root.name + "/cancel", json={"reason": "stop before dispatch"})
        finally:
            release.set()
        future.result(timeout=20)
        assert response.status_code == 200, response.text
        assert response.json()["status"] == "canceled"
        assert client.get("/jobs/" + root.name).json()["status"] == "canceled"
        assert client.post("/jobs/" + root.name + "/cancel", json={"reason": "repeat"}).status_code == 409
        assert not manager._futures and not manager._cancel_tokens
        assert not (root / "tpe").exists()
        assert [record for record in repo.list_runs() if record["job_id"] != root.name] == ancestors
        assert {key: _files(tmp_path / key) for key in files} == files
