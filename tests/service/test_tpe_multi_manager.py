"""Vector manager ownership and replay; synthetic queue fixtures never train."""

from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier, Event

import pytest

from dsnnml.service import tpe_manager
from dsnnml.service.job_manager import JobManager, JobNotRetryableError
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_cancellation import request_tpe_cancellation
from dsnnml.service.tpe_queue import transition_queued_multi_retry, transition_queued_multi_root
from dsnnml.service.tpe_unstarted import close_unstarted_multi_tpe_run
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_manager import _attach
from tests.service.test_tpe_multi_queue import pending
from tests.service.test_tpe_multi_retry_queue import pending_child
from tests.service.test_tpe_queue import _StopAt


@pytest.mark.parametrize("child", [False, True])
@pytest.mark.parametrize("running", [False, True])
def test_vector_cancel_and_queries_never_generic_persist(tmp_path, monkeypatch, child, running):
    manager = JobManager(tmp_path)
    try:
        repo, root = pending_child(tmp_path, generation=3) if child else pending(tmp_path)
        _attach(manager, repo, root)
        monkeypatch.setattr(manager, "_persist", lambda *a: pytest.fail("generic persistence"))
        monkeypatch.setattr(manager, "_finalize_canceled", lambda *a, **k: pytest.fail("generic cancellation"))
        if running:
            (transition_queued_multi_retry if child else transition_queued_multi_root)(repo, tmp_path, root.name, start=True)
        before = repo.get_run(root.name)
        result = manager.cancel(root.name, reason="vector cancel")
        if running:
            assert result["status"] == "running" and result["cancel_requested"]
            assert repo.get_run(root.name) == before
            assert manager.runtime_observation(root.name)["cancel_request_status"] == "recorded"
        else:
            assert result["status"] == "canceled" and root.name not in manager._futures
        assert manager.get(root.name) == repo.get_run(root.name)
        assert next(item for item in manager.list() if item["job_id"] == root.name) == repo.get_run(root.name)
        assert manager.get_card(root.name) is None
        with pytest.raises(ValueError):
            manager.open_verified_tpe_model(root.name)
    finally:
        manager.shutdown()


@pytest.mark.parametrize("child", [False, True])
@pytest.mark.parametrize("state", ["pending", "unused", "cancel_requested", "started"])
def test_vector_restart_never_relaunches_or_generically_fails_started_run(tmp_path, child, state):
    repo, root = pending_child(tmp_path, generation=3) if child else pending(tmp_path)
    if state != "pending":
        (transition_queued_multi_retry if child else transition_queued_multi_root)(repo, tmp_path, root.name, start=True)
    if state == "cancel_requested":
        request_tpe_cancellation(repo, tmp_path, root.name, reason="durable stop")
    elif state == "started":
        (root / "tpe-partial.bin").write_bytes(b"retained")
    before, files = repo.get_run(root.name), _files(root)
    manager = JobManager(tmp_path)
    try:
        expected = {"pending": "pending", "unused": "failed", "cancel_requested": "canceled", "started": "running"}[state]
        assert manager.get(root.name)["status"] == expected
        assert not manager._futures and not manager._cancel_tokens
        if state in {"pending", "started"}:
            assert repo.get_run(root.name) == before and _files(root) == files
    finally:
        manager.shutdown()


@pytest.mark.parametrize("child", [False, True])
@pytest.mark.parametrize("canceled", [False, True])
def test_vector_restart_repairs_only_existing_terminal_replica(tmp_path, child, canceled):
    from dsnnml.domain.cancellation import CancellationRequested

    repo, root = pending_child(tmp_path) if child else pending(tmp_path)
    (transition_queued_multi_retry if child else transition_queued_multi_root)(repo, tmp_path, root.name, start=True)
    with pytest.raises(CancellationRequested):
        close_unstarted_multi_tpe_run(repo, tmp_path, root.name, canceled=canceled, reason="owned unused stop",
                                     cancellation_token=_StopAt("tpe_failure_before_status_replace"))
    final, files = repo.get_run(root.name), _files(root)
    manager = JobManager(tmp_path)
    try:
        assert manager.get(root.name) == final and final["status"] == ("canceled" if canceled else "failed")
        after = _files(root)
        pending_name = str(Path("unstarted-" + final["status"] + "-completion") / "status.pending.json")
        expected = dict(files)
        expected["status.json"] = expected.pop(pending_name)
        assert after == expected
        assert files["status.json"] != after["status.json"] and not manager._futures
    finally:
        manager.shutdown()


@pytest.mark.parametrize("winner", ["cancel", "start"])
def test_vector_manager_thread_cancel_races_one_dispatch(tmp_path, monkeypatch, winner):
    manager = JobManager(tmp_path)
    entered, release = Event(), Event()
    calls = []
    try:
        repo, root = pending_child(tmp_path, generation=3, materialize=False)
        monkeypatch.setattr(tpe_manager, "require_tpe_runtime", lambda owner: {})
        monkeypatch.setattr(manager, "_persist", lambda *a: pytest.fail("generic persistence"))
        original = manager._run

        def worker(*args):
            if winner == "cancel":
                entered.set()
                assert release.wait(20)
            original(*args)

        def lifecycle(*args, **kwargs):
            calls.append(args[2])
            entered.set()
            assert release.wait(20)
            assert kwargs["cancellation_token"].is_requested

        monkeypatch.setattr(manager, "_run", worker)
        monkeypatch.setattr("dsnnml.service.tpe_multi_lifecycle.execute_multi_tpe_lifecycle", lifecycle)
        tpe_manager.enqueue_registered_multi_retry(manager, root.name)
        assert entered.wait(20)
        with manager._lock:
            future = manager._futures[root.name]
        result = manager.cancel(root.name, reason="thread cancel")
        assert result["status"] == ("canceled" if winner == "cancel" else "running")
        release.set()
        future.result(timeout=20)
        assert calls == ([] if winner == "cancel" else [root.name])
        assert not manager._futures and not manager._cancel_tokens and not (root / "tpe").exists()
    finally:
        release.set()
        manager.shutdown()


def test_vector_concurrent_submit_has_only_one_owner(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    barrier, release, entered = Barrier(2), Event(), Event()
    calls = []
    try:
        repo, root = pending_child(tmp_path, materialize=False)
        monkeypatch.setattr(tpe_manager, "require_tpe_runtime", lambda owner: {})

        def lifecycle(*args, **kwargs):
            calls.append(args[2])
            entered.set()
            assert release.wait(20)

        monkeypatch.setattr("dsnnml.service.tpe_multi_lifecycle.execute_multi_tpe_lifecycle", lifecycle)

        def submit():
            barrier.wait(timeout=20)
            try:
                return tpe_manager.enqueue_registered_multi_retry(manager, root.name)["job_id"]
            except OrderConflictError:
                return "conflict"

        with ThreadPoolExecutor(max_workers=2) as pool:
            jobs = [pool.submit(submit) for _ in range(2)]
            assert sorted(job.result(timeout=20) for job in jobs) == sorted([root.name, "conflict"])
        assert entered.wait(20)
        with manager._lock:
            future = manager._futures[root.name]
        release.set()
        future.result(timeout=20)
        assert calls == [root.name] and len(repo.list_runs()) == 2
    finally:
        release.set()
        manager.shutdown()


def test_vector_generic_retry_is_rejected_before_any_reservation(tmp_path):
    repo, root = pending_child(tmp_path)
    manager = JobManager(tmp_path)
    try:
        before = repo.list_runs(), _files(tmp_path)
        with pytest.raises(JobNotRetryableError, match="多目标TPE"):
            manager._prepare_retry("run")
        assert (repo.list_runs(), _files(tmp_path)) == before
    finally:
        manager.shutdown()


def test_vector_pool_rejection_preserves_pending_authority(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        repo, root = pending_child(tmp_path, materialize=False)
        monkeypatch.setattr(tpe_manager, "require_tpe_runtime", lambda owner: {})

        def reject(*args, **kwargs):
            raise RuntimeError("pool rejected")

        monkeypatch.setattr(manager._pool, "submit", reject)
        before = repo.get_run(root.name)
        with pytest.raises(RuntimeError, match="pool rejected"):
            tpe_manager.enqueue_registered_multi_retry(manager, root.name)
        assert repo.get_run(root.name) == before and not manager._futures and not manager._cancel_tokens
        assert manager.runtime_observation(root.name)["coordination_required"]
    finally:
        manager.shutdown()
