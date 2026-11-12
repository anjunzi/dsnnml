"""Actual closed vector sources: register a child, never grant execution."""

import os
from concurrent.futures import ThreadPoolExecutor
from functools import partial
from pathlib import Path

import pytest

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service import tpe_multi_delivery_dispatch as recovery_dispatch
from dsnnml.service import tpe_multi_root_dispatch as root_dispatch
from dsnnml.service import tpe_multi_training_dispatch as training_dispatch
from dsnnml.service.job_manager import JobManager
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_admission import submit_multi
from dsnnml.service.tpe_data_access import TPEDataAccessDenied
from dsnnml.service.tpe_manager import enqueue_registered_multi_retry
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_admission import prepared
from tests.service.test_tpe_multi_delivery_dispatch_failures import _stage_fault
from tests.service.test_tpe_multi_manager_http_cpu import _wait
from tests.service.test_tpe_multi_retry_plan import _stop
from tests.service.test_tpe_multi_retry_preparation_failure_cpu import _fault_worker
from tests.service.test_tpe_multi_root_dispatch_failures import _export_failure
from tests.service.test_tpe_multi_training_stop_closure import (
    _canceled_training,
    _interrupted_training,
)
from tests.service.test_tpe_supervision import _crashed
from tests.training.test_tpe_multi_objective_replay import specification


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU/data observer requires Windows Job handles")
@pytest.mark.parametrize("mode", ["failed", "interrupted"])
def test_actual_closed_root_registers_one_pending_child_without_dispatch_and_replays(tmp_path, monkeypatch, mode):
    from dsnnml.service.tpe_multi_retry_admission import register_multi_retry

    order, _, _ = prepared(tmp_path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    manager = JobManager(tmp_path)
    try:
        with monkeypatch.context() as patch:
            # Actual owned worker raises after a saved epoch; no fake receipt.
            patch.setattr(root_dispatch, "_search_worker",
                          partial(_stop, completed=False) if mode == "failed" else _interrupted_training)
            root, reused = submit_multi(manager, order, idempotency_key="failed-vector-root", allowed_roots=[tmp_path])
            assert not reused
            _wait(manager, root["job_id"])
        source = manager.get(root["job_id"])
        assert source["status"] == "failed" and source["attempt"] == 1
        source_files = _files(tmp_path / source["job_id"])
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: register_multi_retry(
                manager, source["job_id"], idempotency_key="retry-once", allowed_roots=[tmp_path],
                reason="continue the frozen search"), range(2)))
        assert sorted(reused for _, reused in results) == [False, True]
        pending = results[0][0]
        assert pending == results[1][0] and pending["status"] == "pending"
        assert pending["internal_execution_contract"] == MULTI_CONTRACT
        assert pending["source_job_id"] == source["job_id"] == pending["root_job_id"]
        assert pending["attempt"] == 2 and pending["retry_reason"] == "continue the frozen search"
        assert manager.get(pending["job_id"]) == pending and len(manager.list()) == 2
        assert manager.get_order(order["order_id"])["order"] == order
        assert not (tmp_path / pending["job_id"]).exists()
        assert not manager._futures and not manager._cancel_tokens
        assert manager.get(source["job_id"]) == source and _files(tmp_path / source["job_id"]) == source_files
        with pytest.raises(OrderConflictError):
            register_multi_retry(manager, source["job_id"], idempotency_key="retry-once", allowed_roots=[tmp_path],
                                 reason="different request must not reuse original key")
        with pytest.raises(OrderConflictError, match="branch"):
            register_multi_retry(manager, source["job_id"], idempotency_key="branch-is-forbidden", allowed_roots=[tmp_path])
        assert len(manager.list()) == 2
    finally:
        manager.shutdown()
    (tmp_path / "data.npz").write_bytes(b"source changed after original child registration")
    manager = JobManager(tmp_path)
    try:
        assert register_multi_retry(manager, source["job_id"], idempotency_key="retry-once", allowed_roots=[tmp_path],
                                    reason="continue the frozen search") == (pending, True)
        assert manager.get(source["job_id"]) == source and _files(tmp_path / source["job_id"]) == source_files
        assert not (tmp_path / pending["job_id"]).exists()
        assert not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU/data observer requires Windows Job handles")
def test_actual_export_then_import_failure_registers_third_generation_without_training(tmp_path, monkeypatch):
    from dsnnml.service.tpe_multi_retry_admission import register_multi_retry

    order, _, _ = prepared(tmp_path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    manager = JobManager(tmp_path)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(root_dispatch, "_export_worker", _export_failure)
            root, _ = submit_multi(manager, order, idempotency_key="export-failed-root", allowed_roots=[tmp_path])
            _wait(manager, root["job_id"])
        source = manager.get(root["job_id"])
        assert source["status"] == "failed" and source["tpe_export_settlement"]["phase"] == "failed"
        root_files = _files(tmp_path / source["job_id"])
        second, reused = register_multi_retry(manager, source["job_id"], idempotency_key="second",
                                               allowed_roots=[tmp_path])
        assert not reused and second["status"] == "pending" and second["attempt"] == 2
        assert not (tmp_path / second["job_id"]).exists()
        with monkeypatch.context() as patch:
            # Actual import then owned exit; helper rejects optimizer updates.
            patch.setattr(recovery_dispatch, "_preparation_worker", partial(_stage_fault, stage="preparation"))
            enqueue_registered_multi_retry(manager, second["job_id"])
            _wait(manager, second["job_id"])
        second = manager.get(second["job_id"])
        bill = second["tpe_preparation_settlement"]
        assert second["status"] == "failed" and bill["phase"] == "interrupted"
        assert bill["reserved_epochs"] == 2 and bill["remaining_seconds"] > 0
        assert bill["charged_seconds"] > source["tpe_export_settlement"]["charged_seconds"]
        assert list((tmp_path / second["job_id"] / "tpe-delivery-recovery").rglob("*.pt"))
        second_files = _files(tmp_path / second["job_id"])
        # Even though the direct parent is intact, a changed older ancestor
        # must not be ignored. Restore only this synthetic test's input bytes.
        ancestor_order = tmp_path / source["job_id"] / "order.json"
        original_order = ancestor_order.read_bytes()
        ancestor_order.write_bytes(b"{}")
        try:
            with pytest.raises(ValueError):
                register_multi_retry(manager, second["job_id"], idempotency_key="third", allowed_roots=[tmp_path])
            assert len(manager.list()) == 2
        finally:
            ancestor_order.write_bytes(original_order)
        third, reused = register_multi_retry(manager, second["job_id"], idempotency_key="third",
                                              allowed_roots=[tmp_path])
        assert not reused and third["status"] == "pending" and third["attempt"] == 3
        assert third["source_job_id"] == second["job_id"] and third["root_job_id"] == source["job_id"]
        assert not (tmp_path / third["job_id"]).exists() and len(manager.list()) == 3
        assert manager.get(source["job_id"]) == source and _files(tmp_path / source["job_id"]) == root_files
        assert manager.get(second["job_id"]) == second and _files(tmp_path / second["job_id"]) == second_files
        assert not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU/data observer requires Windows Job handles")
def test_actual_finalization_failure_uses_latest_bill_and_keeps_partial_artifacts(tmp_path, monkeypatch):
    from dsnnml.service.tpe_multi_retry_admission import register_multi_retry

    class FailAfterFinalProof(CancellationToken):
        def raise_if_requested(self, safe_point=""):
            super().raise_if_requested(safe_point)
            if safe_point == "tpe_completion_evidence_checked":
                raise OSError("test finalization failure after actual proof")

    order, _, _ = prepared(tmp_path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    manager = JobManager(tmp_path)
    try:
        with monkeypatch.context() as patch:
            patch.setattr("dsnnml.service.job_manager.CancellationToken", FailAfterFinalProof)
            root, _ = submit_multi(manager, order, idempotency_key="finalization-failed-root", allowed_roots=[tmp_path])
            _wait(manager, root["job_id"])
        source = manager.get(root["job_id"])
        bill = source["tpe_finalization"]
        assert source["status"] == "failed" and bill["phase"] == "failed" and bill["partial_files"]
        assert source["tpe_publication_settlement"]["phase"] == "published"
        assert bill["charged_seconds"] > source["tpe_publication_settlement"]["charged_seconds"]
        assert bill["reserved_epochs"] == 2 and bill["remaining_seconds"] > 0
        source_files = _files(tmp_path / source["job_id"])
        unrelated = tmp_path / "not-approved-source"
        unrelated.mkdir()
        open_file = Path.open

        def deny_data_bytes(path, *args, **kwargs):
            if path.name == "data.npz":
                raise AssertionError("data bytes read before operator directory authorization")
            return open_file(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", deny_data_bytes)
            with pytest.raises(TPEDataAccessDenied):
                register_multi_retry(manager, source["job_id"], idempotency_key="out-of-scope",
                                     allowed_roots=[unrelated])
        assert manager.list() == [source] and not list(tmp_path.glob("retry-*"))
        pending, reused = register_multi_retry(manager, source["job_id"], idempotency_key="finalize-next",
                                                allowed_roots=[tmp_path])
        assert not reused and pending["status"] == "pending" and pending["attempt"] == 2
        assert not (tmp_path / pending["job_id"]).exists() and len(manager.list()) == 2
        assert manager.get(source["job_id"]) == source and _files(tmp_path / source["job_id"]) == source_files
        assert not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU/data observer requires Windows Job handles")
@pytest.mark.parametrize("stage", ["verification", "preparation"])
def test_actual_training_preparation_failure_registers_next_generation(tmp_path, monkeypatch, stage):
    from dsnnml.service.tpe_multi_retry_admission import register_multi_retry

    order, _, _ = prepared(tmp_path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    manager = JobManager(tmp_path)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(root_dispatch, "_search_worker", partial(_stop, completed=False))
            root, _ = submit_multi(manager, order, idempotency_key="training-failed-root", allowed_roots=[tmp_path])
            _wait(manager, root["job_id"])
        source = manager.get(root["job_id"])
        root_files = _files(tmp_path / source["job_id"])
        second, _ = register_multi_retry(manager, source["job_id"], idempotency_key="training-second",
                                          allowed_roots=[tmp_path])
        with monkeypatch.context() as patch:
            patch.setattr(training_dispatch, "_" + stage + "_worker", partial(_fault_worker, stage=stage, mode="failed"))
            enqueue_registered_multi_retry(manager, second["job_id"])
            _wait(manager, second["job_id"])
        second = manager.get(second["job_id"])
        bill = second["tpe_retry_preparation_settlement"]
        assert second["status"] == "failed" and bill["phase"] == "failed" and bill["stage"] == stage
        assert bill["reserved_epochs"] == (2 if stage == "verification" else 3)
        assert bill["remaining_seconds"] > 0 and not bill["recovery_authorized"]
        second_files = _files(tmp_path / second["job_id"])
        third, reused = register_multi_retry(manager, second["job_id"], idempotency_key="training-third",
                                              allowed_roots=[tmp_path])
        assert not reused and third["status"] == "pending" and third["attempt"] == 3
        assert third["source_job_id"] == second["job_id"] and third["root_job_id"] == source["job_id"]
        assert not (tmp_path / third["job_id"]).exists()
        assert manager.get(source["job_id"]) == source and _files(tmp_path / source["job_id"]) == root_files
        assert manager.get(second["job_id"]) == second and _files(tmp_path / second["job_id"]) == second_files
        assert not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()


@pytest.mark.parametrize("key,reason", [(None, ""), ("", ""), (" ", ""), (True, ""), ("x" * 129, ""),
                                        ("valid", None), ("valid", True), ("valid", "x" * 501)])
def test_invalid_retry_request_is_rejected_before_manager_access(key, reason):
    from dsnnml.service.tpe_multi_retry_admission import register_multi_retry

    with pytest.raises(ValueError, match="bounded reason and nonblank idempotency key"):
        register_multi_retry(None, "source", idempotency_key=key, allowed_roots=None, reason=reason)


def test_retry_requires_operator_directories_before_manager_access():
    from dsnnml.service.tpe_multi_retry_admission import register_multi_retry

    with pytest.raises(ValueError, match="operator-approved data directories"):
        register_multi_retry(None, "source", idempotency_key="valid", allowed_roots=[])


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU/data observer requires Windows Job handles")
@pytest.mark.parametrize("fault", ["budget", "scope", "data", "tamper", "missing_stop"])
def test_actual_failed_source_rejects_invalid_recovery_without_child_identity(tmp_path, monkeypatch, fault):
    from dsnnml.service.tpe_multi_retry_admission import register_multi_retry

    order, _, _ = prepared(tmp_path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    manager = JobManager(tmp_path)
    try:
        with monkeypatch.context() as patch:
            worker = partial(_stop, completed=False)
            patch.setattr(root_dispatch, "_search_worker", worker)
            if fault == "budget":
                execute = root_dispatch._execute

                def exhaust(request, target, owner, seconds, token):
                    if target is worker:
                        record = owner.record

                        def elapsed_upper_bound(stopped):
                            # Real owned stop, conservative time injected before
                            # first immutable receipt; not a timing/SLA result.
                            assert stopped["tree"]["exitcode"] == 0
                            return record({**stopped, "elapsed_seconds": stopped["elapsed_seconds"] + 120.})
                        owner.record = elapsed_upper_bound
                    return execute(request, target, owner, seconds, token)

                patch.setattr(root_dispatch, "_execute", exhaust)
            root, _ = submit_multi(manager, order, idempotency_key="rejected-root", allowed_roots=[tmp_path])
            _wait(manager, root["job_id"])
        source = manager.get(root["job_id"])
        assert source["status"] == "failed"
        roots, error, match = [tmp_path], ValueError, None
        if fault == "scope":
            allowed = tmp_path / "unrelated"
            allowed.mkdir()
            roots, error = [allowed], TPEDataAccessDenied
        elif fault == "data":
            (tmp_path / "data.npz").write_bytes(b"not the frozen data")
        elif fault == "tamper":
            (tmp_path / source["job_id"] / "order.json").write_bytes(b"{}")
        elif fault == "missing_stop":
            (tmp_path / source["job_id"] / "tpe-supervised-exit.json").unlink()
            error = (ValueError, FileNotFoundError)
        else:
            match = "remaining source budget"
        files = _files(tmp_path / source["job_id"])
        with pytest.raises(error, match=match):
            register_multi_retry(manager, source["job_id"], idempotency_key="must-not-register", allowed_roots=roots)
        assert manager.list() == [source] and not list(tmp_path.glob("retry-*"))
        assert _files(tmp_path / source["job_id"]) == files
        assert not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU/data observer requires Windows Job handles")
@pytest.mark.parametrize("mode,status", [("canceled", "canceled"), ("unknown", "running"), ("unstarted", "failed")])
def test_actual_canceled_unknown_or_unused_source_never_registers_recovery(tmp_path, monkeypatch, mode, status):
    from dsnnml.service.tpe_multi_retry_admission import register_multi_retry

    class FailBeforeDispatch(CancellationToken):
        def raise_if_requested(self, safe_point=""):
            super().raise_if_requested(safe_point)
            if safe_point == "tpe_multi_lifecycle_before_dispatch":
                raise OSError("test failure before any numerical worker")

    order, _, _ = prepared(tmp_path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    manager = JobManager(tmp_path)
    try:
        with monkeypatch.context() as patch:
            if mode == "unstarted":
                patch.setattr("dsnnml.service.job_manager.CancellationToken", FailBeforeDispatch)
            else:
                patch.setattr(root_dispatch, "_search_worker", _canceled_training if mode == "canceled" else _crashed)
            root, _ = submit_multi(manager, order, idempotency_key="unavailable-root", allowed_roots=[tmp_path])
            _wait(manager, root["job_id"])
        source = manager.get(root["job_id"])
        assert source["status"] == status
        files = _files(tmp_path / source["job_id"])
        with pytest.raises((ValueError, FileNotFoundError)):
            register_multi_retry(manager, source["job_id"], idempotency_key="unavailable-next", allowed_roots=[tmp_path])
        assert manager.list() == [source] and not list(tmp_path.glob("retry-*"))
        assert _files(tmp_path / source["job_id"]) == files
        assert not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()
