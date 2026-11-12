"""Manager integration must bypass generic acceptance and destructive cleanup."""

import os
from concurrent.futures import Future

import pytest

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service.job_manager import JobManager
from dsnnml.service.tpe_cancellation import request_tpe_cancellation
from dsnnml.service.tpe_queue import transition_queued_tpe_run
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_queue import _pending


def _attach(manager, repo, root):
    manager._jobs[root.name] = repo.get_run(root.name)
    manager._cancel_tokens[root.name] = CancellationToken()
    manager._futures[root.name] = Future()


def test_manager_queued_cancel_never_uses_generic_persistence(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        repo, root = _pending(tmp_path)
        _attach(manager, repo, root)
        monkeypatch.setattr(manager, "_persist", lambda *a: pytest.fail("generic persistence"))
        monkeypatch.setattr(manager, "_finalize_canceled", lambda *a, **k: pytest.fail("generic cancel"))
        result = manager.cancel(root.name, reason="queued stop")
        assert result["status"] == "canceled" and manager.get(root.name) == repo.get_run(root.name)
        assert root.name not in manager._futures and root.name not in manager._cancel_tokens
        assert not (root / "tpe").exists()
    finally:
        manager.shutdown()


def test_manager_running_cancel_preserves_authority_and_serves_current_state(tmp_path):
    manager = JobManager(tmp_path)
    try:
        repo, root = _pending(tmp_path)
        _attach(manager, repo, root)
        transition_queued_tpe_run(repo, tmp_path, root.name, start=True)
        before = repo.get_run(root.name)
        result = manager.cancel(root.name, reason="running stop")
        assert result["status"] == "running" and result["cancel_requested"]
        assert repo.get_run(root.name) == before and manager.get(root.name) == before
        assert manager.list()[0] == before
        assert manager._cancel_tokens[root.name].is_requested
    finally:
        manager.shutdown()


@pytest.mark.parametrize("state", ["pending", "unused", "cancel_requested", "started"])
def test_restart_never_generically_overwrites_tpe(tmp_path, state):
    repo, root = _pending(tmp_path)
    if state != "pending":
        transition_queued_tpe_run(repo, tmp_path, root.name, start=True)
    if state == "cancel_requested":
        request_tpe_cancellation(repo, tmp_path, root.name, reason="persisted stop")
    elif state == "started":
        (root / "tpe-supervision-start.json").write_text("{}")
    before, files = repo.get_run(root.name), _files(root)
    manager = JobManager(tmp_path)
    try:
        expected = {"pending": "pending", "unused": "failed", "cancel_requested": "canceled", "started": "running"}[state]
        assert manager.get(root.name)["status"] == expected
        if state in {"pending", "started"}:
            assert repo.get_run(root.name) == before and _files(root) == files
        assert not manager._futures
    finally:
        manager.shutdown()


def test_queue_submission_failure_does_not_generic_fail_tpe(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        repo, root = _pending(tmp_path)
        run = repo.get_run(root.name)

        def reject(*a, **k):
            raise RuntimeError("executor rejected")

        monkeypatch.setattr(manager._pool, "submit", reject)
        with pytest.raises(RuntimeError, match="executor rejected"):
            manager._enqueue_run(run, repo.get_run_with_order(root.name)["order"], reserved=True)
        assert repo.get_run(root.name) == run and run["status"] == "pending"
        assert root.name not in manager._futures and root.name not in manager._cancel_tokens
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("mode", ["success", "cancel", "unknown"])
def test_real_manager_tpe_path_bypasses_generic_lifecycle(tmp_path, monkeypatch, mode):
    from dsnnml.service import tpe_root_dispatch as dispatch
    from tests.service.test_tpe_supervision import _crashed

    manager = JobManager(tmp_path)
    try:
        repo, root = _pending(tmp_path)

        def forbidden(*a, **k):
            pytest.fail("TPE used generic acceptance or artifact cleanup")

        monkeypatch.setattr(manager, "_apply_acceptance", forbidden)
        monkeypatch.setattr(manager, "_quarantine_final_artifacts", forbidden)
        monkeypatch.setattr(manager, "_cleanup_succeeded_deferred_checkpoints", forbidden)
        persist = manager._persist

        def pending_only(info):
            assert info["status"] == "pending"
            return persist(info)

        monkeypatch.setattr(manager, "_persist", pending_only)
        if mode == "unknown":
            monkeypatch.setattr(dispatch, "_search_worker", _crashed)
        elif mode == "cancel":
            settle = dispatch.settle_export_supervision

            def cancel_after_export(*args, **kwargs):
                result = settle(*args, **kwargs)
                accepted = manager.cancel(root.name, reason="real manager cancel")
                assert accepted["cancel_requested"] and accepted["status"] == "running"
                return result

            monkeypatch.setattr(dispatch, "settle_export_supervision", cancel_after_export)
        manager._enqueue_run(repo.get_run(root.name), repo.get_run_with_order(root.name)["order"], reserved=True)
        with manager._lock:
            future = manager._futures[root.name]
        future.result(timeout=180)
        expected = {"success": "succeeded", "cancel": "canceled", "unknown": "running"}[mode]
        assert manager.get(root.name) == repo.get_run(root.name)
        assert manager.get(root.name)["status"] == expected
        assert root.name not in manager._futures and root.name not in manager._cancel_tokens
        if mode == "unknown":
            assert (root / "tpe-supervised-exit.json").exists()
        elif mode == "cancel":
            assert repo.get_run(root.name)["tpe_export_settlement"]["phase"] == "exported"
        else:
            assert "tpe_completion" in repo.get_run(root.name)
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("kind", ["training", "recovery"])
@pytest.mark.parametrize("cancel", [False, True])
def test_real_manager_retry_lifecycle_preserves_source(tmp_path, monkeypatch, kind, cancel):
    from dsnnml.service.tpe_completion import load_completed_tpe_run
    from dsnnml.service.tpe_journal import _bytes

    manager = JobManager(tmp_path)
    try:
        if kind == "training":
            from dsnnml.service import tpe_training_dispatch as dispatch
            from tests.service.test_tpe_training_dispatch import _source_and_retry

            repo, source_root, root = _source_and_retry(tmp_path)
            bill_field, settle_name = "tpe_export_settlement", "settle_export_supervision"
        else:
            from dsnnml.service import tpe_delivery_dispatch as dispatch
            from tests.service.test_tpe_delivery_dispatch import _source_and_retry

            repo, source_root, root = _source_and_retry(tmp_path, monkeypatch)
            bill_field, settle_name = "tpe_recovery_export_settlement", "settle_recovery_export_supervision"
        source, source_files = repo.get_run_with_order(source_root.name), _files(source_root)
        # The fixture registers a clean child; the manager owns its pending start.
        pending = {**repo.get_run(root.name), "status": "pending"}
        repo.upsert_run(pending)
        (root / "status.json").write_bytes(_bytes(pending))

        def forbidden(*a, **k):
            pytest.fail("TPE retry used generic acceptance or cleanup")

        monkeypatch.setattr(manager, "_apply_acceptance", forbidden)
        monkeypatch.setattr(manager, "_quarantine_final_artifacts", forbidden)
        monkeypatch.setattr(manager, "_cleanup_succeeded_deferred_checkpoints", forbidden)
        if cancel:
            settle = getattr(dispatch, settle_name)

            def cancel_after_export(*args, **kwargs):
                result = settle(*args, **kwargs)
                before = repo.get_run(root.name)
                response = manager.cancel(root.name, reason="retry owner cancel")
                assert response["cancel_requested"] and repo.get_run(root.name) == before
                return result

            monkeypatch.setattr(dispatch, settle_name, cancel_after_export)
        manager._enqueue_run(pending, repo.get_run_with_order(root.name)["order"], reserved=True)
        with manager._lock:
            future = manager._futures[root.name]
        future.result(timeout=600)
        final = repo.get_run(root.name)
        assert manager.get(root.name) == final
        assert final["status"] == ("canceled" if cancel else "succeeded")
        assert final[bill_field]["phase"] == "exported" and final[bill_field]["settlement_performed"]
        assert final[bill_field]["charged_seconds"] > 0
        if cancel:
            assert "tpe_publication" not in final and "tpe_completion" not in final
        else:
            assert load_completed_tpe_run(repo, tmp_path, root.name)["run"] == final
        assert root.name not in manager._futures and root.name not in manager._cancel_tokens
        assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files
    finally:
        manager.shutdown()
