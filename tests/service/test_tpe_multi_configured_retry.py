"""Trusted vector recovery gate; no public route is opened by this adapter."""

import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from threading import Barrier

import pytest
from pydantic import ValidationError

from dsnnml.service import tpe_multi_delivery_dispatch as recovery_dispatch
from dsnnml.service import tpe_multi_root_dispatch as root_dispatch
from dsnnml.service import tpe_public_admission as admission
from dsnnml.service.job_manager import JobManager
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_admission import submit_multi
from dsnnml.service.tpe_data_access import TPEDataAccessDenied
from dsnnml.service.tpe_order_contract import CONTRACT, MULTI_CONTRACT, SEEDED_CONTRACT
from dsnnml.service.tpe_submission_schema import TPERetryRequest
from tests.service import test_tpe_multi_delivery_dispatch as recovery_helpers
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_admission import prepared
from tests.service.test_tpe_multi_manager_http_cpu import _wait
from tests.service.test_tpe_multi_root_dispatch_failures import _publication_failure
from tests.training.test_tpe_multi_objective_replay import specification


@pytest.mark.parametrize("enabled", [False, None, 1, "true"])
def test_recovery_requires_explicit_gate_before_access(enabled):
    with pytest.raises(admission.TPESubmissionDisabled):
        admission.retry_multi_configured(None, "missing", None, enabled=enabled, data_roots=None)


def test_recovery_requires_scope_and_validated_body_before_access(tmp_path):
    with pytest.raises(admission.TPESubmissionDisabled):
        admission.retry_multi_configured(None, "missing", None, enabled=True, data_roots=[])
    with pytest.raises(TypeError, match="validated request model"):
        admission.retry_multi_configured(None, "missing", {}, enabled=True, data_roots=[tmp_path])


@pytest.mark.parametrize("field,value", [
    ("idempotency_key", " "), ("idempotency_key", "x" * 129),
    ("idempotency_key", 1), ("reason", "x" * 501), ("reason", None),
])
def test_mutated_recovery_request_is_revalidated_before_source_access(tmp_path, field, value):
    body = TPERetryRequest(idempotency_key="valid")
    setattr(body, field, value)
    with pytest.raises(ValidationError):
        admission.retry_multi_configured(None, "missing", body, enabled=True, data_roots=[tmp_path])


def test_missing_source_is_distinct_from_ineligible_source_without_registration(tmp_path):
    manager = JobManager(tmp_path)
    try:
        with pytest.raises(admission.TPERetrySourceMissing):
            admission.retry_multi_configured(manager, "missing", TPERetryRequest(idempotency_key="valid"),
                                              enabled=True, data_roots=[tmp_path])
        assert manager.list() == [] and manager.list_orders() == []
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Actual vector source, concurrent registration and executor rejection")
def test_concurrent_duplicate_after_executor_rejection_preserves_pending_identity(tmp_path, monkeypatch):
    order, _, _ = prepared(tmp_path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = specification()["multi_objective"]
    manager = JobManager(tmp_path)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(root_dispatch, "_publication_worker", _publication_failure)
            source, _ = submit_multi(manager, order, idempotency_key="queue-root", allowed_roots=[tmp_path])
            _wait(manager, source["job_id"])
        source = manager.get(source["job_id"])
        assert source["status"] == "failed"
        original = _files(tmp_path / source["job_id"])
        body = TPERetryRequest(idempotency_key="queue-child", reason="continue delivery")
        submissions = []

        def reject_executor(*args, **kwargs):
            submissions.append(True)
            raise RuntimeError("test executor rejected submission")

        barrier = Barrier(2)

        def request():
            barrier.wait(timeout=10)
            try:
                return admission.retry_multi_configured(manager, source["job_id"], body,
                                                         enabled=True, data_roots=[tmp_path])
            except RuntimeError as error:
                assert str(error) == "test executor rejected submission"
                return None

        # Fault only the standard-library executor boundary, not registration,
        # proof inspection, data observation or queue authorization.
        with monkeypatch.context() as patch:
            patch.setattr(manager._pool, "submit", reject_executor)
            with ThreadPoolExecutor(max_workers=2) as callers:
                futures = [callers.submit(request) for _ in range(2)]
                results = [future.result(timeout=90) for future in futures]
        assert results.count(None) == 1 and len(submissions) == 1
        child, replayed = next(result for result in results if result is not None)
        assert replayed and child["status"] == "pending" and child["attempt"] == 2
        assert len(manager.list()) == 2 and not manager._futures and not manager._cancel_tokens
        assert _files(tmp_path / source["job_id"]) == original
    finally:
        manager.shutdown()

    (tmp_path / "data.npz").write_bytes(b"no reauthorization for pending replay")
    manager = JobManager(tmp_path)
    try:
        assert admission.retry_multi_configured(manager, source["job_id"], body,
            enabled=True, data_roots=[tmp_path]) == (child, True)
        with pytest.raises(OrderConflictError):
            admission.retry_multi_configured(manager, source["job_id"],
                TPERetryRequest(idempotency_key=body.idempotency_key, reason="changed reason"),
                enabled=True, data_roots=[tmp_path])
        assert len(manager.list()) == 2 and not manager._futures and not manager._cancel_tokens
        assert _files(tmp_path / source["job_id"]) == original
    finally:
        manager.shutdown()


@pytest.mark.parametrize("changes", [
    {"status": "pending"}, {"status": "running"}, {"status": "canceled"},
    {"internal_execution_contract": CONTRACT}, {"internal_execution_contract": SEEDED_CONTRACT},
    {"attempt": True}, {"attempt": 0}, {"attempt": "1"},
])
def test_source_inventory_cannot_authorize_other_contracts_or_invalid_attempts(tmp_path, changes):
    # Inventory-only negative fixtures never claim numerical execution evidence.
    manager = JobManager(tmp_path)
    try:
        run = {"job_id": "root", "order_id": "order", "device": "cpu", "status": "failed",
               "delivery_options": {}, "internal_execution_contract": MULTI_CONTRACT,
               "source_job_id": "", "root_job_id": "root", "attempt": 1, **changes}
        manager._orders.reserve(order={"order_id": "order", "delivery_options": {}}, job_id="root",
            request_fingerprint="inventory-negative-only", idempotency_key=None,
            initial_run={**run, "status": "pending"})
        manager._orders.upsert_run(run)
        before = manager.list_orders()
        with pytest.raises(admission.TPERetryNotAvailable):
            admission.retry_multi_configured(manager, "root", TPERetryRequest(idempotency_key="valid"),
                                              enabled=True, data_roots=[tmp_path])
        assert manager.list_orders() == before and not manager._futures
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Actual owned vector recovery and isolated CPU observation")
def test_actual_configured_recovery_authorizes_once_and_replays_without_data_or_training(tmp_path, monkeypatch):
    order, _, _ = prepared(tmp_path)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["multi_objective"] = (
        specification()["multi_objective"])
    manager = JobManager(tmp_path)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(root_dispatch, "_publication_worker", _publication_failure)
            source, _ = submit_multi(manager, order, idempotency_key="configured-root", allowed_roots=[tmp_path])
            _wait(manager, source["job_id"])
        source = manager.get(source["job_id"])
        assert source["status"] == "failed"
        original = _files(tmp_path / source["job_id"])
        body = TPERetryRequest(idempotency_key="continue-delivery", reason="retry original delivery")
        unrelated = tmp_path / "unrelated"
        unrelated.mkdir()
        open_file = Path.open

        def forbid_data_read(path, *args, **kwargs):
            if path.name == "data.npz":
                raise AssertionError("unauthorized or replayed request read dataset bytes")
            return open_file(path, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", forbid_data_read)
            with pytest.raises(admission.TPESubmissionDisabled):
                admission.retry_multi_configured(manager, source["job_id"], body, enabled=False, data_roots=[tmp_path])
            with pytest.raises(TPEDataAccessDenied):
                admission.retry_multi_configured(manager, source["job_id"], body, enabled=True, data_roots=[unrelated])
        assert manager.list() == [source] and not manager._futures
        for stage, worker in (("verification", recovery_helpers._verify), ("preparation", recovery_helpers._prepare),
                              ("export", recovery_helpers._export), ("publication", recovery_helpers._publish)):
            monkeypatch.setattr(recovery_dispatch, "_" + stage + "_worker", worker)
        child, reused = admission.retry_multi_configured(manager, source["job_id"], body,
                                                         enabled=True, data_roots=[tmp_path])
        assert not reused and child["attempt"] == 2 and child["source_job_id"] == source["job_id"]
        _wait(manager, child["job_id"])
        final = manager.get(child["job_id"])
        assert final["status"] == "succeeded" and final["tpe_finalization"]["reserved_epochs"] == 2
        assert final["tpe_finalization"]["remaining_seconds"] > 0
        with pytest.raises(admission.TPERetryNotAvailable):
            admission.retry_multi_configured(manager, child["job_id"], body,
                                              enabled=True, data_roots=[tmp_path])
        assert manager.get(source["job_id"]) == source and _files(tmp_path / source["job_id"]) == original
    finally:
        manager.shutdown()

    # A new manager returns committed identity even when current data is no
    # longer readable/authorized. This is not new permission or dispatch.
    (tmp_path / "data.npz").write_bytes(b"test data changed after completed recovery")
    manager = JobManager(tmp_path)
    try:
        with monkeypatch.context() as patch:
            patch.setattr(Path, "open", forbid_data_read)
            assert admission.retry_multi_configured(manager, source["job_id"], body,
                enabled=True, data_roots=[unrelated]) == (final, True)
        assert len(manager.list()) == 2 and not manager._futures and not manager._cancel_tokens
        assert manager.get(source["job_id"]) == source and _files(tmp_path / source["job_id"]) == original
    finally:
        manager.shutdown()
