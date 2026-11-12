"""Restart repairs only an already committed, matching closure replica."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.job_manager import JobManager
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_manager import reconcile_terminal
from dsnnml.service.tpe_queue import transition_queued_tpe_run
from dsnnml.service.tpe_unstarted import close_unstarted_tpe_run
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_queue import _pending, _StopAt
from tests.service.test_tpe_root_dispatch import _setup


def _failed_training_export(context):
    import torch

    from dsnnml.service.tpe_training_dispatch import _export_worker

    def fail(*args, **kwargs):
        raise OSError("training retry export failure")

    torch.onnx.export = fail
    return _export_worker(context)


@pytest.mark.parametrize("canceled", [False, True])
def test_restart_repairs_committed_unstarted_close_only(tmp_path, monkeypatch, canceled):
    repo, root = _setup(tmp_path)
    with pytest.raises(CancellationRequested):
        close_unstarted_tpe_run(repo, tmp_path, root.name, canceled=canceled, reason="original close",
            cancellation_token=_StopAt("tpe_failure_before_status_replace"))
    final = repo.get_run(root.name)
    assert (root / "status.json").read_bytes() != _bytes(final)
    monkeypatch.setattr(JobManager, "_enqueue_run", lambda *a, **k: pytest.fail("redispatch"))
    manager = JobManager(tmp_path)
    try:
        assert manager.get(root.name) == final
        assert (root / "status.json").read_bytes() == _bytes(final)
        assert not manager._futures and not manager._cancel_tokens
        files = _files(root)
    finally:
        manager.shutdown()
    manager = JobManager(tmp_path)
    try:
        assert _files(root) == files and repo.get_run(root.name) == final
    finally:
        manager.shutdown()


def test_restart_repairs_committed_queue_cancellation(tmp_path):
    repo, root = _pending(tmp_path)
    with pytest.raises(CancellationRequested):
        transition_queued_tpe_run(repo, tmp_path, root.name, start=False, reason="queue stop",
            cancellation_token=_StopAt("tpe_queue_before_status_replace"))
    final = repo.get_run(root.name)
    manager = JobManager(tmp_path)
    try:
        assert manager.get(root.name) == final
        assert (root / "status.json").read_bytes() == _bytes(final)
        assert not manager._futures
    finally:
        manager.shutdown()


@pytest.mark.parametrize("fault", ["status", "intent", "ambiguous", "missing_intent", "run"])
def test_restart_does_not_repair_foreign_or_ambiguous_terminal(tmp_path, fault):
    repo, root = _setup(tmp_path)
    with pytest.raises(CancellationRequested):
        close_unstarted_tpe_run(repo, tmp_path, root.name, canceled=False, reason="original close",
            cancellation_token=_StopAt("tpe_failure_before_status_replace"))
    directory = root / "unstarted-failed-completion"
    if fault == "status":
        (root / "status.json").write_text("{}")
    elif fault == "intent":
        (directory / "entry.json").write_text("{}")
    elif fault == "ambiguous":
        (root / "tpe-root-failure-completion").mkdir()
    elif fault == "missing_intent":
        (directory / "entry.json").unlink()
    else:
        repo.upsert_run({**repo.get_run(root.name), "error": "another close"})
    final, files = repo.get_run(root.name), _files(root)
    manager = JobManager(tmp_path)
    try:
        assert repo.get_run(root.name) == final and _files(root) == files
        assert not manager._futures
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("cancel", [False, True])
def test_restart_repairs_real_delivery_close_without_reexecution(tmp_path, monkeypatch, cancel):
    from dsnnml.service import tpe_failure_completion as completion
    from dsnnml.service import tpe_root_dispatch as dispatch
    from tests.service.test_tpe_root_dispatch import _fail_export

    manager = JobManager(tmp_path)
    repo, root = _pending(tmp_path)
    original_check = completion._check

    def interrupt_replica(token, point):
        if point == "tpe_failure_before_status_replace":
            raise RuntimeError("simulated replica interruption")
        return original_check(token, point)

    monkeypatch.setattr(completion, "_check", interrupt_replica)
    if cancel:
        settle = dispatch.settle_export_supervision

        def cancel_after_export(*args, **kwargs):
            result = settle(*args, **kwargs)
            manager.cancel(root.name, reason="cancel before publication")
            return result

        monkeypatch.setattr(dispatch, "settle_export_supervision", cancel_after_export)
    else:
        monkeypatch.setattr(dispatch, "_export_worker", _fail_export)
    try:
        manager._enqueue_run(repo.get_run(root.name), repo.get_run_with_order(root.name)["order"], reserved=True)
        with manager._lock:
            future = manager._futures[root.name]
        future.result(timeout=180)
        final = repo.get_run(root.name)
        assert final["status"] == ("canceled" if cancel else "failed")
        assert (root / "status.json").read_bytes() != _bytes(final)
    finally:
        manager.shutdown()


    before = _files(root)
    monkeypatch.setattr(completion, "_check", original_check)
    monkeypatch.setattr(JobManager, "_enqueue_run", lambda *a, **k: pytest.fail("restart dispatched"))
    manager = JobManager(tmp_path)
    try:
        assert repo.get_run(root.name) == manager.get(root.name) == final
        assert (root / "status.json").read_bytes() == _bytes(final)
        after = _files(root)
        changed = {key for key in set(before) | set(after) if before.get(key) != after.get(key)}
        pending = [key for key in before if key.replace("\\", "/").endswith("/status.pending.json")]
        assert len(pending) == 1
        assert changed == {"status.json", pending[0]}
        assert not manager._futures
    finally:
        manager.shutdown()


@pytest.mark.parametrize("canceled", [False, True])
def test_synced_terminal_restart_never_repeats_numerical_verification(tmp_path, monkeypatch, canceled):
    repo, root = _setup(tmp_path)
    final, _ = close_unstarted_tpe_run(repo, tmp_path, root.name, canceled=canceled, reason="already closed")
    files = _files(root)

    def forbidden(*args, **kwargs):
        pytest.fail("synchronized terminal repeated closure verification")

    monkeypatch.setattr("dsnnml.service.tpe_manager.close_unstarted_tpe_run", forbidden)
    monkeypatch.setattr("dsnnml.service.tpe_failure_completion._close_failure", forbidden)
    manager = JobManager(tmp_path)
    try:
        assert manager.get(root.name) == final and _files(root) == files
        assert not manager._futures
    finally:
        manager.shutdown()


@pytest.mark.parametrize("fault", ["running", "stale", "contract"])
def test_terminal_coordinator_rejects_wrong_authority_before_any_write(tmp_path, fault):
    manager = JobManager(tmp_path)
    try:
        repo, root = _setup(tmp_path)
        if fault != "running":
            close_unstarted_tpe_run(repo, tmp_path, root.name, canceled=False, reason="closed")
        info = repo.get_run(root.name)
        if fault == "stale":
            info = {**info, "error": "stale snapshot"}
        elif fault == "contract":
            info = {**info, "internal_execution_contract": "other"}
        before, files = repo.get_run(root.name), _files(root)
        with pytest.raises(ValueError, match="current stopped TPE"):
            reconcile_terminal(manager, info)
        assert repo.get_run(root.name) == before and _files(root) == files
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("kind", ["training", "recovery"])
@pytest.mark.parametrize("cancel", [False, True])
def test_real_retry_restart_preserves_ancestry_and_ledger(tmp_path, monkeypatch, kind, cancel):
    from dsnnml.service import tpe_failure_completion as completion

    manager = JobManager(tmp_path)
    try:
        if kind == "training":
            from dsnnml.service import tpe_training_dispatch as dispatch
            from tests.service.test_tpe_training_dispatch import _source_and_retry

            repo, source_root, root = _source_and_retry(tmp_path)
            fail_export = _failed_training_export
            settle_name, bill_field = "settle_export_supervision", "tpe_export_settlement"
        else:
            from dsnnml.service import tpe_delivery_dispatch as dispatch
            from tests.service.test_tpe_delivery_dispatch import _source_and_retry
            from tests.service.test_tpe_delivery_reservation import (
                _recovery_export_worker_failed as fail_export,
            )

            repo, source_root, root = _source_and_retry(tmp_path, monkeypatch)
            settle_name, bill_field = "settle_recovery_export_supervision", "tpe_recovery_export_settlement"
        source, source_files = repo.get_run_with_order(source_root.name), _files(source_root)
        pending = {**repo.get_run(root.name), "status": "pending"}
        repo.upsert_run(pending)
        (root / "status.json").write_bytes(_bytes(pending))
        original_check = completion._check

        def interrupt_replica(token, point):
            if point == "tpe_failure_before_status_replace":
                raise RuntimeError("retry close replica interrupted")
            return original_check(token, point)

        monkeypatch.setattr(completion, "_check", interrupt_replica)
        if cancel:
            settle = getattr(dispatch, settle_name)

            def cancel_after_export(*args, **kwargs):
                result = settle(*args, **kwargs)
                assert manager.cancel(root.name, reason="retry cancel")["cancel_requested"]
                return result

            monkeypatch.setattr(dispatch, settle_name, cancel_after_export)
        else:
            monkeypatch.setattr(dispatch, "_export_worker", fail_export)
        manager._enqueue_run(pending, repo.get_run_with_order(root.name)["order"], reserved=True)
        with manager._lock:
            future = manager._futures[root.name]
        future.result(timeout=600)
        final = repo.get_run(root.name)
        assert final["status"] == ("canceled" if cancel else "failed")
        assert final[bill_field]["charged_seconds"] > 0
        assert (root / "status.json").read_bytes() != _bytes(final)
        assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files
    finally:
        manager.shutdown()
    before = _files(root)
    monkeypatch.setattr(completion, "_check", original_check)
    monkeypatch.setattr(JobManager, "_enqueue_run", lambda *a, **k: pytest.fail("restart redispatched"))
    manager = JobManager(tmp_path)
    try:
        assert repo.get_run(root.name) == manager.get(root.name) == final
        assert (root / "status.json").read_bytes() == _bytes(final)
        after = _files(root)
        changed = {key for key in set(before) | set(after) if before.get(key) != after.get(key)}
        pending_files = [key for key in before if key.replace("\\", "/").endswith("/status.pending.json")]
        assert len(pending_files) == 1 and changed == {"status.json", pending_files[0]}
        assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files
        assert not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()
