"""Dedicated child dispatch preserves prepared replicas and queue ownership."""

import os
from concurrent.futures import Future, ThreadPoolExecutor
from threading import Barrier, Event

import pytest

from dsnnml.service import tpe_manager
from dsnnml.service.job_manager import JobManager
from dsnnml.service.order_repository import OrderConflictError
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_queue import pending_child


@pytest.mark.parametrize("winner", ["cancel", "start"])
def test_real_threads_cancel_before_or_after_child_queue_transition(tmp_path, monkeypatch, winner):
    # Actual manager threads and SQLite transitions; numerical work is stubbed.
    manager = JobManager(tmp_path)
    entered, release = Event(), Event()
    calls = []
    try:
        repository, root = pending_child(tmp_path, materialize=False)
        source, files = repository.get_run_with_order("run"), _files(tmp_path / "run")
        monkeypatch.setattr(tpe_manager, "require_tpe_runtime", lambda owner: {})
        monkeypatch.setattr(manager, "_persist", lambda *a: pytest.fail("generic persist"))
        original = manager._run

        def worker(*args):
            if winner == "cancel":
                entered.set()
                assert release.wait(20), "cancel-side barrier timed out"
            original(*args)

        def lifecycle(*args, **kwargs):
            calls.append(args[2:])
            entered.set()
            assert release.wait(20), "start-side barrier timed out"
            assert kwargs["cancellation_token"].is_requested

        monkeypatch.setattr(manager, "_run", worker)
        monkeypatch.setattr("dsnnml.service.tpe_seed_retry_lifecycle.execute_seeded_retry_lifecycle", lifecycle)
        tpe_manager.enqueue_registered_seeded_retry(manager, root.name)
        assert entered.wait(20)
        with manager._lock:
            future = manager._futures[root.name]
        with ThreadPoolExecutor(max_workers=1) as callers:
            response = callers.submit(manager.cancel, root.name, reason="concurrent cancel").result(timeout=20)
        assert response["status"] == ("canceled" if winner == "cancel" else "running")
        if winner == "start":
            assert response["cancel_requested"]
            assert manager.runtime_observation(root.name)["cancel_request_status"] == "recorded"
        release.set()
        future.result(timeout=20)
        assert calls == ([] if winner == "cancel" else [("run", root.name)])
        assert not manager._futures and not manager._cancel_tokens
        assert repository.get_run_with_order("run") == source and _files(tmp_path / "run") == files
        assert not (root / "tpe").exists()
    finally:
        release.set()
        manager.shutdown()


def test_two_concurrent_child_submissions_have_one_owner(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    barrier, entered, release = Barrier(2), Event(), Event()
    calls = []
    try:
        repository, root = pending_child(tmp_path, materialize=False)
        monkeypatch.setattr(tpe_manager, "require_tpe_runtime", lambda owner: {})

        def lifecycle(*args, **kwargs):
            calls.append(args[2:])
            entered.set()
            assert release.wait(20)

        monkeypatch.setattr("dsnnml.service.tpe_seed_retry_lifecycle.execute_seeded_retry_lifecycle", lifecycle)

        def submit():
            barrier.wait(timeout=20)
            try:
                return tpe_manager.enqueue_registered_seeded_retry(manager, root.name)["job_id"]
            except OrderConflictError:
                return "conflict"

        with ThreadPoolExecutor(max_workers=2) as callers:
            first, second = callers.submit(submit), callers.submit(submit)
            assert sorted([first.result(timeout=20), second.result(timeout=20)]) == sorted([root.name, "conflict"])
        assert entered.wait(20)
        with manager._lock:
            future = manager._futures[root.name]
        release.set()
        future.result(timeout=20)
        assert calls == [("run", root.name)]
        assert len(repository.list_runs()) == 2
        assert not manager._futures and not manager._cancel_tokens
    finally:
        release.set()
        manager.shutdown()


@pytest.mark.parametrize("mode", ["queued_cancel", "start", "rejected"])
def test_child_dispatch_and_cancel_do_not_generic_persist_or_redispatch(tmp_path, monkeypatch, mode):
    manager = JobManager(tmp_path)
    try:
        repository, root = pending_child(tmp_path, materialize=False)
        before = repository.get_run(root.name)
        monkeypatch.setattr(tpe_manager, "require_tpe_runtime", lambda owner: {})
        monkeypatch.setattr(manager, "_persist", lambda *a: pytest.fail("generic persist"))
        queued, calls = [], []

        def submit(*args):
            queued.append(args)
            if mode == "rejected":
                raise RuntimeError("executor rejected")
            return Future()

        monkeypatch.setattr(manager._pool, "submit", submit)
        monkeypatch.setattr("dsnnml.service.tpe_seed_retry_lifecycle.execute_seeded_retry_lifecycle",
                            lambda *a, **k: calls.append(a[2:]))
        monkeypatch.setattr("dsnnml.service.tpe_seed_root_lifecycle.execute_seeded_root_lifecycle",
                            lambda *a, **k: pytest.fail("child used root lifecycle"))
        if mode == "rejected":
            with pytest.raises(RuntimeError, match="executor rejected"):
                tpe_manager.enqueue_registered_seeded_retry(manager, root.name)
            assert repository.get_run(root.name) == before
        else:
            assert tpe_manager.enqueue_registered_seeded_retry(manager, root.name) == before
            if mode == "queued_cancel":
                assert manager.cancel(root.name, reason="queued child stop")["status"] == "canceled"
            else:
                function, *args = queued[0]
                function(*args)
                function(*args)  # Re-observation cannot acquire dispatch again.
                assert calls == [("run", root.name)]
                assert repository.get_run(root.name)["status"] == "running"
        files = _files(root)
        with pytest.raises(OrderConflictError):
            tpe_manager.enqueue_registered_seeded_retry(manager, root.name)
        assert len(queued) == 1 and _files(root) == files
        assert not manager._futures and not manager._cancel_tokens
        if mode != "start":
            assert not calls
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Actual owned Windows minimal CPU manager retry")
@pytest.mark.parametrize("outcome", ["failed", "succeeded"])
def test_real_manager_child_dispatch_and_restart(tmp_path, monkeypatch, outcome):
    from fastapi.testclient import TestClient

    from dsnnml.service import tpe_seed_root_execution as execution
    from dsnnml.service.app import create_app
    from dsnnml.service.node_runner import NodeExecutionError
    from dsnnml.service.tpe_retry_admission import register_seeded_retry
    from dsnnml.service.tpe_seed_root_failure import close_seeded_root_training_failure
    from tests.service import test_tpe_seed_root_execution as fixtures
    from tests.service.test_tpe_seed_root_retry_bridge import _partial_actual_root

    original = fixtures.order_fixture

    def budget(path):
        order = original(path)
        if outcome == "succeeded":
            order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"].update(
                max_reserved_epochs=12, timeout_seconds=600)
        return order

    monkeypatch.setattr(fixtures, "order_fixture", budget)
    manager = JobManager(tmp_path)
    try:
        repository = fixtures.registered_root(tmp_path)
        monkeypatch.setattr(execution, "_seeded_root_worker", _partial_actual_root)
        with pytest.raises(NodeExecutionError):
            execution.execute_owned_seeded_root(repository, tmp_path, "run")
        close_seeded_root_training_failure(repository, tmp_path, "run", error="actual root failed")
        source, files = repository.get_run_with_order("run"), _files(tmp_path / "run")
        child, _ = register_seeded_retry(manager, "run", idempotency_key="manager", allowed_roots=[tmp_path])
        monkeypatch.setattr(manager, "_persist", lambda *a: pytest.fail("generic persist"))
        for name in ("_apply_acceptance", "_quarantine_final_artifacts", "_cleanup_succeeded_deferred_checkpoints"):
            monkeypatch.setattr(manager, name, lambda *a, **k: pytest.fail("generic lifecycle"))
        tpe_manager.enqueue_registered_seeded_retry(manager, child["job_id"])
        with manager._lock:
            future = manager._futures[child["job_id"]]
        future.result(timeout=600)
        final = manager.get(child["job_id"])
        assert final["status"] == outcome
        if outcome == "failed":
            assert "epoch budget" in final["error"]
        assert final == repository.get_run(child["job_id"])
        assert not manager._futures and not manager._cancel_tokens
        assert repository.get_run_with_order("run") == source and _files(tmp_path / "run") == files
        before = _files(tmp_path / child["job_id"])
        if outcome == "succeeded":
            card = manager.get_card(child["job_id"])
            assert isinstance(card, dict)
            assert _files(tmp_path / child["job_id"]) == before
    finally:
        manager.shutdown()
    restarted = JobManager(tmp_path)
    try:
        assert restarted.get(child["job_id"]) == final
        assert not restarted._futures and _files(tmp_path / child["job_id"]) == before
        if outcome == "succeeded":
            model = tmp_path / child["job_id"] / "onnx/blackbox_step.onnx"
            expected = model.read_bytes()
            app = create_app(jobs_dir=tmp_path)
            with TestClient(app) as client:
                url = "/jobs/" + child["job_id"]
                response = client.get(url)
                assert response.status_code == 200 and response.json()["status"] == "succeeded"
                response = client.get(url + "/card")
                assert response.status_code == 200 and response.json() == card
                response = client.get(url + "/model")
                assert response.status_code == 200 and response.content == expected
                assert client.get(url + "/bundle").status_code == 404
                assert client.get(url + "/fmu").status_code == 404
                assert _files(tmp_path / child["job_id"]) == before
                assert repository.get_run(child["job_id"]) == final
                assert not restarted._futures and not app.state.manager._futures
                model.write_bytes(expected + b"tampered")
                damaged = _files(tmp_path / child["job_id"])
                response = client.get(url + "/model")
                assert response.status_code == 409
                assert response.json()["error"]["code"] == "JOB_ARTIFACTS_INVALID"
                assert _files(tmp_path / child["job_id"]) == damaged
                assert repository.get_run(child["job_id"]) == final
    finally:
        restarted.shutdown()
