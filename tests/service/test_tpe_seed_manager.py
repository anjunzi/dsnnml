"""Seeded roots use owned manager execution, query and artifact proof paths."""

import os

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.job_manager import JobManager
from dsnnml.service.tpe_cancellation import request_tpe_cancellation
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_queue import transition_queued_seeded_root
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_manager import _attach
from tests.service.test_tpe_seed_queue import pending


def test_child_runtime_observation_reads_source_bound_request_without_writes(tmp_path):
    from dsnnml.service.tpe_queue import transition_queued_seeded_retry
    from tests.service.test_tpe_seed_queue import pending_child

    manager = JobManager(tmp_path)
    try:
        repository, root = pending_child(tmp_path)
        _attach(manager, repository, root)
        transition_queued_seeded_retry(repository, tmp_path, root.name, start=True)
        request_tpe_cancellation(repository, tmp_path, root.name, reason="child durable")
        before, files = repository.get_run(root.name), _files(root)
        observed = manager.runtime_observation(root.name)
        assert observed["cancel_request_status"] == "recorded" and observed["cancel_requested"]
        assert repository.get_run(root.name) == before and _files(root) == files
        assert not manager._cancel_tokens[root.name].is_requested
        repository.upsert_run({**repository.get_run("run"), "note": "changed source"})
        assert manager.runtime_observation(root.name)["cancel_request_status"] == "unreadable"
    finally:
        manager.shutdown()


@pytest.mark.parametrize("running", [False, True])
def test_cancel_and_query_never_generic_persist(tmp_path, monkeypatch, running):
    manager = JobManager(tmp_path)
    try:
        repo = pending(tmp_path)
        root = tmp_path / "run"
        _attach(manager, repo, root)
        if running:
            transition_queued_seeded_root(repo, tmp_path, "run", start=True)
        before = repo.get_run("run")
        monkeypatch.setattr(manager, "_persist", lambda *a: pytest.fail("generic persistence"))
        result = manager.cancel("run", reason="seeded manager cancel")
        assert result["status"] == ("running" if running else "canceled")
        assert manager.get("run") == repo.get_run("run") == manager.list()[0]
        observation = manager.runtime_observation("run")
        if running:
            assert result["cancel_requested"] and repo.get_run("run") == before
            assert observation["cancel_request_status"] == "recorded"
        else:
            assert "run" not in manager._futures
        assert manager.get_card("run") is None
    finally:
        manager.shutdown()


@pytest.mark.parametrize("state", ["pending", "unused", "cancel_requested", "started"])
def test_restart_preserves_unknown_seeded_owner(tmp_path, state):
    repo = pending(tmp_path)
    root = tmp_path / "run"
    if state != "pending":
        transition_queued_seeded_root(repo, tmp_path, "run", start=True)
    if state == "cancel_requested":
        request_tpe_cancellation(repo, tmp_path, "run", reason="durable")
    if state == "started":
        (root / "tpe-supervision-start.json").write_text("{}")
    before, files = repo.get_run("run"), _files(root)
    manager = JobManager(tmp_path)
    try:
        assert manager.get("run") == before and _files(root) == files
        assert not manager._futures
        assert manager.runtime_observation("run")["coordination_required"]
    finally:
        manager.shutdown()


def test_queue_rejection_retains_pending_authority(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        repo = pending(tmp_path)
        before = repo.get_run("run")
        def reject(*a, **k):
            raise RuntimeError("executor rejected")
        monkeypatch.setattr(manager._pool, "submit", reject)
        with pytest.raises(RuntimeError, match="executor rejected"):
            manager._enqueue_run(before, repo.get_run_with_order("run")["order"], reserved=True)
        assert repo.get_run("run") == before
        assert "run" not in manager._futures and "run" not in manager._cancel_tokens
    finally:
        manager.shutdown()


def test_http_seeded_runtime_and_artifact_guards(tmp_path):
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        manager = app.state.manager
        repo = pending(tmp_path)
        run = {**repo.get_run("run"), "submitted_at": "2026-10-16T00:00:00+08:00"}
        repo.upsert_run(run)
        (tmp_path / "run/status.json").write_bytes(_bytes(run))
        _attach(manager, repo, tmp_path / "run")
        transition_queued_seeded_root(repo, tmp_path, "run", start=True)
        request_tpe_cancellation(repo, tmp_path, "run", reason="durable")
        before, files = repo.get_run("run"), _files(tmp_path / "run")
        response = client.get("/jobs/run")
        assert response.status_code == 200
        assert response.json()["runtime_observation"]["cancel_request_status"] == "recorded"
        assert not manager._cancel_tokens["run"].is_requested
        assert client.get("/jobs/run/fmu").status_code == 404
        assert client.get("/jobs/run/bundle").status_code == 404
        assert repo.get_run("run") == before and _files(tmp_path / "run") == files


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned CPU manager")
@pytest.mark.parametrize("mode", ["failed", "success"])
def test_real_manager_executes_owned_seeded_root(tmp_path, monkeypatch, mode):
    from dsnnml.service import tpe_seed_root_execution as execution
    from tests.service import test_tpe_seed_root_execution as fixtures
    from tests.service.test_tpe_seed_root_retry_bridge import _partial_actual_root

    original = fixtures.order_fixture
    def order(path):
        value = original(path)
        value["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 300
        return value
    monkeypatch.setattr(fixtures, "order_fixture", order)
    manager = JobManager(tmp_path)
    try:
        repo = pending(tmp_path)
        def forbidden(*a, **k):
            pytest.fail("seeded used generic lifecycle or cleanup")
        for name in ("_apply_acceptance", "_quarantine_final_artifacts", "_cleanup_succeeded_deferred_checkpoints"):
            monkeypatch.setattr(manager, name, forbidden)
        persist = manager._persist
        def pending_only(info):
            assert info["status"] == "pending"
            return persist(info)
        monkeypatch.setattr(manager, "_persist", pending_only)
        if mode == "failed":
            monkeypatch.setattr(execution, "_seeded_root_worker", _partial_actual_root)
        manager._enqueue_run(repo.get_run("run"), repo.get_run_with_order("run")["order"], reserved=True)
        with manager._lock:
            future = manager._futures["run"]
        future.result(timeout=420)
        assert manager.get("run")["status"] == ("failed" if mode == "failed" else "succeeded")
        assert manager.get("run") == repo.get_run("run") == manager.list()[0]
        assert "run" not in manager._futures and "run" not in manager._cancel_tokens
        if mode == "success":
            before = _files(tmp_path / "run")
            assert isinstance(manager.get_card("run"), dict)
            with manager.open_verified_tpe_model("run") as stream:
                assert stream.read() == (tmp_path / "run/onnx/blackbox_step.onnx").read_bytes()
            assert _files(tmp_path / "run") == before
    finally:
        manager.shutdown()
