"""Actual seeded recovery HTTP must authorize before historical dataset reads."""

import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service import tpe_seed_root_execution as execution
from dsnnml.service.app import create_app
from dsnnml.service.job_manager import JobManager
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_retry_admission import register_seeded_retry
from dsnnml.service.tpe_seed_root_failure import close_seeded_root_training_failure
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_root_execution import registered_root
from tests.service.test_tpe_seed_root_retry_bridge import _partial_actual_root


@pytest.mark.skipif(os.name != "nt", reason="Actual owned seeded failure and isolated data observation")
def test_real_seeded_retry_http_rejects_scope_before_read_and_replay_never_reopens_data(tmp_path, monkeypatch):
    repository = registered_root(tmp_path)
    with monkeypatch.context() as patch:
        patch.setattr(execution, "_seeded_root_worker", _partial_actual_root)
        with pytest.raises(NodeExecutionError, match="actual root partial seed failure"):
            execution.execute_owned_seeded_root(repository, tmp_path, "run")
    close_seeded_root_training_failure(repository, tmp_path, "run", error="actual root failure")
    source = repository.get_run("run")
    files = _files(tmp_path / "run")
    unrelated = tmp_path / "unrelated"
    unrelated.mkdir()
    open_file = Path.open
    denied_reads = []

    def deny_dataset_read(path, *args, **kwargs):
        if path.name == "data.npz":
            denied_reads.append(path.name)
            raise AssertionError("seeded proof read data before current operator authorization")
        return open_file(path, *args, **kwargs)

    app = create_app(jobs_dir=tmp_path, tpe_data_roots=[unrelated], tpe_seeded_retry_enabled=True)
    with TestClient(app) as client:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", deny_dataset_read)
            response = client.post("/cnn/tpe/seeded/jobs/run/retry", json={"idempotency_key": "blocked"})
        assert denied_reads == [], "HTTP admission attempted an unauthorized dataset read"
        assert response.status_code == 403, response.text
        assert str(tmp_path) not in response.text and "data.npz" not in response.text
        assert app.state.manager.list() == [source] and not list(tmp_path.glob("retry-*"))
        assert not app.state.manager._futures and not app.state.manager._cancel_tokens
        assert _files(tmp_path / "run") == files
    manager = JobManager(tmp_path)
    try:
        pending, reused = register_seeded_retry(manager, "run", idempotency_key="approved", allowed_roots=[tmp_path])
        assert not reused and pending["status"] == "pending" and pending["attempt"] == 2
        assert not (tmp_path / pending["job_id"]).exists()
        assert manager.get("run") == source and _files(tmp_path / "run") == files
        assert not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()
    # A committed replay is not a new data permission or an execution request.
    (tmp_path / "data.npz").write_bytes(b"test source changed after pending registration")
    replay_app = create_app(jobs_dir=tmp_path, tpe_data_roots=[unrelated], tpe_seeded_retry_enabled=True)
    with TestClient(replay_app) as client:
        manager = replay_app.state.manager
        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", deny_dataset_read)
            response = client.post("/cnn/tpe/seeded/jobs/run/retry", json={"idempotency_key": "approved"})
        assert response.status_code == 202, response.text
        assert response.json()["idempotent_replay"] and response.json()["job_id"] == pending["job_id"]
        assert response.json()["status"] == "pending" and denied_reads == []
        assert manager.get(pending["job_id"]) == pending
        assert manager.get("run") == source and _files(tmp_path / "run") == files
        assert not (tmp_path / pending["job_id"]).exists()
        assert not manager._futures and not manager._cancel_tokens
