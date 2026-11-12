"""Explicit pending requeue: no new Run, no replica repair, no recovery bypass."""

import os
import threading
from concurrent.futures import Future, ThreadPoolExecutor

import pytest

from dsnnml.service import tpe_admission as admission
from dsnnml.service.job_manager import JobManager
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_queue_coordination import requeue_pending
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_admission import prepared


def _registered(manager, tmp_path, monkeypatch):
    order, _, _ = prepared(tmp_path)

    def observation(*args):
        return {**admission.preview(manager, order), "data_validation": "observed_valid",
                "dataset_sha256": order["data_bindings"]["cnn.training_data"]["checksum"][7:]}

    def reject(*a, **k):
        raise RuntimeError("queue rejected")

    # Only setup observation/runtime are simulated. Registration, persistence
    # and rejection cleanup use their actual implementations.
    with monkeypatch.context() as scoped:
        scoped.setattr(admission, "require_tpe_runtime", lambda _: {})
        scoped.setattr("dsnnml.service.tpe_data_preview.inspect_isolated", observation)
        scoped.setattr(manager._pool, "submit", reject)
        with pytest.raises(RuntimeError, match="queue rejected"):
            admission.submit(manager, order, idempotency_key="queue-fixture")
    return manager._orders.list_runs()[0]


def test_concurrent_requeue_creates_one_local_owner_without_writes(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        run = _registered(manager, tmp_path, monkeypatch)
        root = tmp_path / run["job_id"]
        files = _files(root)
        calls = []

        def queued(*args):
            calls.append(args)
            return Future()

        monkeypatch.setattr(admission, "require_tpe_runtime", lambda _: {})
        monkeypatch.setattr(manager._pool, "submit", queued)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: requeue_pending(manager, run["job_id"]), range(2)))
        assert sorted(r["enqueued"] for r in results) == [False, True]
        assert len(calls) == 1 and manager._orders.get_run(run["job_id"]) == run
        assert _files(root) == files and manager.runtime_observation(run["job_id"])["owner_active"]
        assert len(manager._orders.list_runs()) == 1
        manager._futures[run["job_id"]].cancel()
    finally:
        manager.shutdown()


@pytest.mark.parametrize("fault", ["missing_status", "changed_status", "receipt", "worker", "stale_owner"])
def test_requeue_preserves_incomplete_or_used_evidence(tmp_path, monkeypatch, fault):
    manager = JobManager(tmp_path)
    try:
        run = _registered(manager, tmp_path, monkeypatch)
        run_id = run["job_id"]
        root = tmp_path / run_id
        if fault == "missing_status":
            (root / "status.json").unlink()
        elif fault == "changed_status":
            (root / "status.json").write_text("{}")
        elif fault == "receipt":
            (root / "queue-transition.json").write_text("{}")
        elif fault == "worker":
            (root / "tpe").mkdir()
        else:
            manager._futures[run_id] = Future()
            manager._futures[run_id].set_result(None)
        files = _files(root)
        monkeypatch.setattr(admission, "require_tpe_runtime", lambda _: {})
        monkeypatch.setattr(manager._pool, "submit", lambda *a: pytest.fail("unsafe queue dispatch"))
        with pytest.raises((ValueError, OSError, OrderConflictError)):
            requeue_pending(manager, run_id)
        assert _files(root) == files and manager._orders.get_run(run_id) == run
        assert not manager._cancel_tokens
    finally:
        manager.shutdown()


def test_requeue_pool_rejection_leaves_pending_and_allows_explicit_retry(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        run = _registered(manager, tmp_path, monkeypatch)
        files = _files(tmp_path / run["job_id"])
        monkeypatch.setattr(admission, "require_tpe_runtime", lambda _: {})

        def reject(*a):
            raise RuntimeError("still unavailable")

        monkeypatch.setattr(manager._pool, "submit", reject)
        with pytest.raises(RuntimeError, match="still unavailable"):
            requeue_pending(manager, run["job_id"])
        assert not manager._futures and not manager._cancel_tokens
        assert manager._orders.get_run(run["job_id"]) == run
        monkeypatch.setattr(manager._pool, "submit", lambda *a: Future())
        assert requeue_pending(manager, run["job_id"])["enqueued"]
        assert _files(tmp_path / run["job_id"]) == files
        manager._futures[run["job_id"]].cancel()
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Windows minimal CPU owned execution")
def test_real_restart_explicit_requeue_completes_same_run(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        run = _registered(manager, tmp_path, monkeypatch)
    finally:
        manager.shutdown()
    manager = JobManager(tmp_path)
    try:
        assert manager.runtime_observation(run["job_id"])["coordination_required"]
        result = requeue_pending(manager, run["job_id"])
        assert result == {"run": run, "enqueued": True}
        with manager._lock:
            future = manager._futures[run["job_id"]]
        future.result(timeout=180)
        final = manager.get(run["job_id"])
        assert final["status"] == "succeeded"
        assert final["attempt"] == run["attempt"] == 1
        assert manager.get_card(run["job_id"])["acceptance"] == final["acceptance"]
        assert len(manager._orders.list_runs()) == 1
        assert not manager._futures and not manager._cancel_tokens
        with pytest.raises(ValueError, match="unused actual pending"):
            requeue_pending(manager, run["job_id"])
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Windows minimal CPU shared repository competition")
@pytest.mark.parametrize("cancel_before_start", [False, True])
def test_real_two_managers_compete_for_one_execution(tmp_path, monkeypatch, cancel_before_start):
    from dsnnml.service import tpe_manager

    first = JobManager(tmp_path)
    second = None
    release = threading.Event()
    try:
        run = _registered(first, tmp_path, monkeypatch)
        second = JobManager(tmp_path)
        calls = []
        call_lock = threading.Lock()
        actual_lifecycle = tpe_manager.execute_tpe_lifecycle

        def counted(*args, **kwargs):
            with call_lock:
                calls.append(args[2])
            return actual_lifecycle(*args, **kwargs)

        monkeypatch.setattr(tpe_manager, "execute_tpe_lifecycle", counted)
        futures = []
        for manager in (first, second):
            entered = threading.Event()

            def gated(*args, _run=manager._run, _entered=entered):
                _entered.set()
                if not release.wait(20):
                    raise TimeoutError("test queue gate not released")
                return _run(*args)

            monkeypatch.setattr(manager, "_run", gated)
            assert requeue_pending(manager, run["job_id"])["enqueued"]
            assert entered.wait(5)
            with manager._lock:
                futures.append(manager._futures[run["job_id"]])
        if cancel_before_start:
            assert first.cancel(run["job_id"], reason="cancel both queued owners")["status"] == "canceled"
        release.set()
        for future in futures:
            future.result(timeout=180)
        final = first.get(run["job_id"])
        assert final == second.get(run["job_id"])
        assert final["status"] == ("canceled" if cancel_before_start else "succeeded")
        assert calls == ([] if cancel_before_start else [run["job_id"]])
        assert len(first._orders.list_runs()) == 1 and final["attempt"] == 1
        for manager in (first, second):
            assert not manager._futures and not manager._cancel_tokens
        if not cancel_before_start:
            assert first.get_card(run["job_id"])["acceptance"] == final["acceptance"]
        else:
            assert not any(p.name.startswith("tpe") for p in (tmp_path / run["job_id"]).iterdir())
    finally:
        release.set()
        first.shutdown()
        if second is not None:
            second.shutdown()
