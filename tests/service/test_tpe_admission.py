"""Internal root admission uses actual repository idempotency, no public gate."""

import hashlib
import os
from concurrent.futures import ThreadPoolExecutor

import pytest

from dsnnml.service import tpe_admission as admission
from dsnnml.service.job_manager import JobManager
from dsnnml.service.order_repository import OrderConflictError
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_supervision import prepared as _prepared


def prepared(tmp_path):
    order, request, root = _prepared(tmp_path)
    order["data_bindings"]["cnn.training_data"]["checksum"] = "sha256:" + hashlib.sha256((tmp_path / "data.npz").read_bytes()).hexdigest()
    return order, request, root


@pytest.fixture(autouse=True)
def isolated_observation_for_transaction_tests(request, monkeypatch):
    if "real_" in request.node.name:
        return

    def observe(manager, order):
        return {**admission.preview(manager, order), "data_validation": "observed_valid",
                "dataset_sha256": order["data_bindings"]["cnn.training_data"]["checksum"][7:]}

    monkeypatch.setattr("dsnnml.service.tpe_data_preview.inspect_isolated", observe)


def test_preview_is_readonly_and_does_not_claim_data_validation(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        order, _, root = prepared(tmp_path)
        monkeypatch.setattr(admission, "require_tpe_runtime", lambda _: {"optuna": "4.5.0"})
        files, records = _files(root), manager._orders.list_runs()
        report = admission.preview(manager, order)
        assert report["configuration_valid"] and report["data_validation"] == "not_performed"
        assert not report["writes_performed"] and not report["dispatch_authorized"]
        assert _files(root) == files and manager._orders.list_runs() == records
        assert not (tmp_path / "tpe-preview").exists()
    finally:
        manager.shutdown()


def test_concurrent_replay_registers_one_root_and_dispatches_once(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        monkeypatch.setattr(admission, "require_tpe_runtime", lambda _: {})
        dispatched = []

        def enqueue(info, frozen, *, reserved):
            assert reserved and frozen == order
            dispatched.append(info["job_id"])
            return info

        monkeypatch.setattr(manager, "_enqueue_run", enqueue)
        with ThreadPoolExecutor(max_workers=2) as pool:
            results = list(pool.map(lambda _: admission.submit(manager, order, idempotency_key="same"), range(2)))
        assert len(dispatched) == len(manager._orders.list_runs()) == 1
        assert sorted(replayed for _, replayed in results) == [False, True]
        assert results[0][0] == results[1][0]
        with pytest.raises(OrderConflictError):
            admission.submit(manager, {**order, "name": "changed"}, idempotency_key="same")
        assert len(dispatched) == 1
    finally:
        manager.shutdown()


def test_enqueue_failure_is_not_redispatched_on_replay(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        monkeypatch.setattr(admission, "require_tpe_runtime", lambda _: {})

        def reject(*args, **kwargs):
            raise RuntimeError("queue unavailable")

        monkeypatch.setattr(manager, "_enqueue_run", reject)
        with pytest.raises(RuntimeError, match="queue unavailable"):
            admission.submit(manager, order, idempotency_key="one")
        run, replayed = admission.submit(manager, order, idempotency_key="one")
        assert replayed and run["status"] == "pending"
    finally:
        manager.shutdown()


@pytest.mark.parametrize("stage", ["persist", "pool"])
def test_actual_enqueue_failure_restart_keeps_pending_without_redispatch(tmp_path, monkeypatch, stage):
    manager = JobManager(tmp_path)
    monkeypatch.setattr(admission, "require_tpe_runtime", lambda _: {})
    try:
        order, _, _ = prepared(tmp_path)

        def reject(*args, **kwargs):
            raise RuntimeError("injected enqueue failure")

        with monkeypatch.context() as scoped:
            scoped.setattr(manager if stage == "persist" else manager._pool,
                           "_persist" if stage == "persist" else "submit", reject)
            with pytest.raises(RuntimeError, match="injected enqueue failure"):
                admission.submit(manager, order, idempotency_key="interrupted-enqueue")
        records = manager._orders.list_runs()
        assert len(records) == 1
        run = records[0]
        assert run["status"] == "pending"
        run_id = run["job_id"]
        root = tmp_path / run_id
        files = _files(root)
        assert (root / "order.json").is_file()
        assert (root / "status.json").exists() is (stage == "pool")
        assert not manager._futures and not manager._cancel_tokens
        assert manager.runtime_observation(run_id)["coordination_required"]
    finally:
        manager.shutdown()
    manager = JobManager(tmp_path)
    try:
        monkeypatch.setattr(manager, "_enqueue_run", lambda *a, **k: pytest.fail("restart replay dispatched"))
        monkeypatch.setattr("dsnnml.service.tpe_data_preview.inspect_isolated",
                            lambda *a, **k: pytest.fail("restart replay reinspected data"))
        assert admission.submit(manager, order, idempotency_key="interrupted-enqueue") == (run, True)
        assert manager.get(run_id) == run and _files(root) == files
        observation = manager.runtime_observation(run_id)
        assert observation["coordination_required"] and not observation["owner_active"]
        assert not manager._futures and not manager._cancel_tokens
        assert manager._orders.list_runs() == records
    finally:
        manager.shutdown()


@pytest.mark.parametrize("fault", ["key", "runtime", "field", "options", "checksum"])
def test_bad_admission_does_not_register(tmp_path, monkeypatch, fault):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)

        def runtime(_):
            if fault == "runtime":
                raise ValueError("runtime unavailable")
            return {}

        monkeypatch.setattr(admission, "require_tpe_runtime", runtime)
        if fault == "field":
            order["training_control"] = {}
        if fault == "options":
            order["delivery_options"] = {"fmu": True}
        if fault == "checksum":
            order["data_bindings"]["cnn.training_data"].pop("checksum")
        with pytest.raises(ValueError):
            admission.submit(manager, order, idempotency_key="" if fault == "key" else "key")
        assert not manager._orders.list_runs() and not manager._futures
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Windows owned data preview")
def test_real_changed_dataset_rejected_before_registration(tmp_path):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        (tmp_path / "data.npz").write_bytes(b"changed dataset")
        with pytest.raises(ValueError):
            admission.submit(manager, order, idempotency_key="changed-data")
        assert not manager._orders.list_runs() and not manager._futures
    finally:
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
def test_real_internal_submission_and_restart_replay(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        initial, replayed = admission.submit(manager, order, idempotency_key="real-root")
        assert not replayed
        with manager._lock:
            future = manager._futures[initial["job_id"]]
        future.result(timeout=180)
        final = manager.get(initial["job_id"])
        assert final["status"] == "succeeded"
        assert manager.get_card(final["job_id"])["acceptance"] == final["acceptance"]
        files = _files(tmp_path / final["job_id"])
    finally:
        manager.shutdown()
    manager = JobManager(tmp_path)
    try:
        monkeypatch.setattr(manager, "_enqueue_run", lambda *a, **k: pytest.fail("replay dispatched"))
        monkeypatch.setattr("dsnnml.service.tpe_data_preview.inspect_isolated",
                            lambda *a, **k: pytest.fail("replay repeated data inspection"))
        current, replayed = admission.submit(manager, order, idempotency_key="real-root")
        assert replayed and current == final
        assert _files(tmp_path / final["job_id"]) == files
        assert len(manager._orders.list_runs()) == 1 and not manager._futures
    finally:
        manager.shutdown()


@pytest.mark.parametrize("fault", ["digest", "order", "permission"])
def test_mismatched_observation_never_registers_order(tmp_path, monkeypatch, fault):
    manager = JobManager(tmp_path)
    try:
        order, _, _ = prepared(tmp_path)
        monkeypatch.setattr(admission, "require_tpe_runtime", lambda _: {})

        def mismatch(*args, **kwargs):
            report = {**admission.preview(manager, order), "data_validation": "observed_valid",
                      "dataset_sha256": order["data_bindings"]["cnn.training_data"]["checksum"][7:]}
            report[{"digest": "dataset_sha256", "order": "order_fingerprint", "permission": "dispatch_authorized"}[fault]] = (
                True if fault == "permission" else "wrong")
            return report

        monkeypatch.setattr("dsnnml.service.tpe_data_preview.inspect_isolated", mismatch)
        with pytest.raises(ValueError, match="data observation differs"):
            admission.submit(manager, order, idempotency_key="mismatch")
        assert not manager._orders.list_runs() and not manager._futures
    finally:
        manager.shutdown()
