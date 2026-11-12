"""Retry registration is not a substitute for the child's owned verification."""

import os
from types import SimpleNamespace

import pytest

from dsnnml.service import tpe_retry_admission as admission
from dsnnml.service.job_manager import JobManager
from dsnnml.service.order_repository import OrderConflictError
from tests.service.test_cnn_progress_inspection import _files


def test_retry_registration_uses_clean_child_and_idempotent_repository(tmp_path, monkeypatch):
    from tests.service.test_tpe_retry_registration import root

    manager = JobManager(tmp_path)
    try:
        source = root(manager._orders)
        monkeypatch.setattr(admission, "preview", lambda *a: {})
        monkeypatch.setattr(admission, "prepare_tpe_order", lambda *a: {"context": SimpleNamespace(
            inputs={"training_data": SimpleNamespace(checksum="sha256:" + "0" * 64)})})
        monkeypatch.setattr(admission, "_closed_source", lambda *a: None)
        queued = []

        def enqueue(info, order, *, reserved):
            queued.append(info)
            assert reserved and not any(key.startswith("tpe_") for key in info)
            return info

        monkeypatch.setattr(manager, "_enqueue_run", enqueue)
        child, replayed = admission.submit_retry(manager, "root", idempotency_key="one", reason="continue")
        assert not replayed and child["attempt"] == 2 and child["source_job_id"] == "root"
        assert admission.submit_retry(manager, "root", idempotency_key="one", reason="continue") == (child, True)
        with pytest.raises(OrderConflictError):
            admission.submit_retry(manager, "root", idempotency_key="one", reason="changed")
        with pytest.raises(OrderConflictError):
            admission.submit_retry(manager, "root", idempotency_key="two")
        assert len(queued) == 1 and manager._orders.get_run_with_order("root") == source
    finally:
        manager.shutdown()


@pytest.mark.parametrize("key,reason", [("", ""), (" ", ""), ("a" * 129, ""), ("ok", "r" * 501)])
def test_invalid_retry_request_does_not_register(tmp_path, key, reason):
    manager = JobManager(tmp_path)
    try:
        with pytest.raises(ValueError):
            admission.submit_retry(manager, "missing", idempotency_key=key, reason=reason)
        assert not manager._orders.list_runs()
    finally:
        manager.shutdown()


@pytest.mark.parametrize("fault", ["missing", "entry", "status", "ambiguous"])
def test_incomplete_closed_source_never_registers_child(tmp_path, monkeypatch, fault):
    from dsnnml.service.tpe_journal import _bytes
    from tests.service.test_tpe_retry_registration import root as create_root

    manager = JobManager(tmp_path)
    try:
        source = create_root(manager._orders)
        root = tmp_path / "root"
        root.mkdir()
        (root / "order.json").write_bytes(_bytes(source["order"]))
        (root / "status.json").write_bytes(_bytes(source["run"]))
        if fault == "status":
            (root / "status.json").write_text("{}")
        if fault in ("entry", "ambiguous"):
            directory = root / "tpe-root-failure-completion"
            directory.mkdir()
            (directory / "entry.json").write_text("{}")
        if fault == "ambiguous":
            (root / "tpe-delivery-failure-completion").mkdir()
        monkeypatch.setattr(admission, "preview", lambda *a: {})
        monkeypatch.setattr(admission, "prepare_tpe_order", lambda *a: {"context": SimpleNamespace(
            inputs={"training_data": SimpleNamespace(checksum="sha256:" + "0" * 64)})})
        files = _files(root)
        with pytest.raises(ValueError):
            admission.submit_retry(manager, "root", idempotency_key="no-admission")
        assert len(manager._orders.list_runs()) == 1 and not manager._futures
        assert _files(root) == files and manager._orders.get_run_with_order("root") == source
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Windows owned CPU retry")
def test_real_root_submission_failure_then_registered_retry(tmp_path, monkeypatch):
    from dsnnml.service import tpe_root_dispatch
    from dsnnml.service.tpe_admission import submit
    from tests.service.test_tpe_admission import prepared
    from tests.service.test_tpe_supervision import _partial_tpe_failure

    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        monkeypatch.setattr(tpe_root_dispatch, "_search_worker", _partial_tpe_failure)
        initial, _ = submit(manager, order, idempotency_key="root")
        with manager._lock:
            future = manager._futures[initial["job_id"]]
        future.result(timeout=180)
        source = manager._orders.get_run_with_order(initial["job_id"])
        assert source["run"]["status"] == "failed"
        files = _files(tmp_path / initial["job_id"])
        child, replayed = admission.submit_retry(manager, initial["job_id"], idempotency_key="retry", reason="continue")
        assert not replayed
        with manager._lock:
            future = manager._futures[child["job_id"]]
        future.result(timeout=600)
        final = manager.get(child["job_id"])
        assert final["status"] == "succeeded"
        assert admission.submit_retry(manager, initial["job_id"], idempotency_key="retry", reason="continue") == (final, True)
        assert manager._orders.get_run_with_order(initial["job_id"]) == source
        assert _files(tmp_path / initial["job_id"]) == files
        assert not manager._futures and len(manager._orders.list_runs()) == 2
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Windows owned delivery recovery")
@pytest.mark.parametrize("stage", ["export", "publication"])
def test_real_delivery_retry_admission_does_not_train(tmp_path, monkeypatch, stage):
    from dsnnml.service import tpe_delivery_dispatch, tpe_root_dispatch
    from dsnnml.service.tpe_admission import submit
    from tests.service.test_tpe_admission import prepared
    from tests.service.test_tpe_delivery_dispatch import _export, _prepare, _publish, _verify
    from tests.service.test_tpe_root_dispatch import _fail_export, _fail_publication

    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 300
        monkeypatch.setattr(tpe_root_dispatch, "_export_worker" if stage == "export" else "_publication_worker",
                            _fail_export if stage == "export" else _fail_publication)
        root, _ = submit(manager, order, idempotency_key="delivery-root")
        with manager._lock:
            future = manager._futures[root["job_id"]]
        future.result(timeout=180)
        source = manager._orders.get_run_with_order(root["job_id"])
        assert source["run"]["status"] == "failed"
        assert "tpe_export_settlement" in source["run"]
        source_files = _files(tmp_path / root["job_id"])
        # Child-process probes forbid every optimizer update; verification and
        # import/publication also forbid exporting a replacement model.
        for name, worker in (("_verification_worker", _verify), ("_preparation_worker", _prepare),
                             ("_export_worker", _export), ("_publication_worker", _publish)):
            monkeypatch.setattr(tpe_delivery_dispatch, name, worker)
        child, replayed = admission.submit_retry(manager, root["job_id"], idempotency_key="delivery-only")
        assert not replayed
        with manager._lock:
            future = manager._futures[child["job_id"]]
        future.result(timeout=600)
        final = manager.get(child["job_id"])
        assert final["status"] == "succeeded"
        bill = final["tpe_recovery_export_settlement"]
        assert bill["settlement_performed"] and bill["phase"] == "exported"
        assert bill["charged_seconds"] > source["run"]["tpe_export_settlement"]["charged_seconds"]
        assert manager._orders.get_run_with_order(root["job_id"]) == source
        assert _files(tmp_path / root["job_id"]) == source_files
        assert admission.submit_retry(manager, root["job_id"], idempotency_key="delivery-only") == (final, True)
        assert not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()
