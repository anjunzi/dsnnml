"""Actual JobManager queue and final-state recovery, minimal two-epoch fit."""

import hashlib
import json
import os

import numpy as np
import pytest

from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD, FIELD
from dsnnml.service.anomaly_search_authority import reconstruct_anomaly_search_contexts
from dsnnml.service.job_manager import JobManager
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.stage_manifest import StageManifestStore
from tests.service.test_anomaly_api import _dataset, _request
from tests.service.test_anomaly_search_authority import prepared
from tests.service.test_anomaly_stopped_sources import train_one_epoch_then_fail


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job evidence only")
def test_manager_new_search_preflights_and_runs_two_minimal_candidates(tmp_path):
    path = tmp_path / "new-search.npz"
    arrays = _dataset(path)
    arrays["validation_windows"] = np.zeros((3, 8, 3), dtype=np.float32)
    np.savez(path, **arrays)
    order = _request(path)
    order.update(order_id="new-search", delivery_options={})
    artifact = order["data_bindings"]["detector.training_data"]
    artifact["metadata"]["contract_id"] = "window-anomaly-search-v1"
    artifact["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    parameters = order["recipe_snapshot"]["nodes"][0]["parameters"]
    parameters.update(epochs=1, batch_size=16,
        hpo=dict(search_space={"lr": [.001, .002]}, max_trials=2, timeout_seconds=30, seed=42))
    manager = JobManager(tmp_path / "jobs")
    try:
        run, order_id, replayed = manager._submit_anomaly_search(order, idempotency_key="new-search")
        assert not replayed and order_id == "new-search"
        with manager._lock:
            future = manager._futures.get(run["job_id"])
        if future is not None:
            future.result(timeout=45)
        final = manager._orders.get_run(run["job_id"])
        assert final["status"] == "succeeded", final.get("error")
        assert final["summary"]["hpo"]["reserved_epochs"] == 2
        again, _, replayed = manager._submit_anomaly_search(order, idempotency_key="new-search")
        assert replayed and again["job_id"] == run["job_id"]
        assert (manager.jobs_dir / run["job_id"] / "anomaly-search/supervised-exit.json").is_file()
    finally:
        manager.shutdown()


@pytest.fixture
def simulated_runtime(monkeypatch):
    """Isolate queue/data faults; actual owned-process tests do not use this."""
    from dsnnml.service import anomaly_search_lifecycle as lifecycle

    monkeypatch.setattr(lifecycle, "require_runtime", lambda *a: None)


def test_dispatch_failure_closes_gate_and_replay_never_requeues(tmp_path, monkeypatch, simulated_runtime):
    from dsnnml.service import anomaly_search_lifecycle as lifecycle
    from tests.service.test_anomaly_retry_reservation import evidence
    _, records = prepared(tmp_path)
    manager = JobManager(tmp_path)
    try:
        repo = manager._orders
        repo.reserve(order=records["root"]["order"], job_id="root", request_fingerprint="test", idempotency_key=None)
        repo.upsert_run(records["root"]["run"])
        proof = evidence(repo)
        # Synthetic paid-preview proof isolates real queue/SQLite failure logic.
        def reserve(repository, jobs_root, source_id, initial):
            run, replayed = repository.reserve_retry(source=repository.get_run_with_order(source_id),
                initial_run=initial, anomaly_recovery=proof)
            return {"run": run, "replayed": replayed}
        monkeypatch.setattr(lifecycle, "reserve_anomaly_retry", reserve)
        calls = []
        def fail(*args, **kwargs):
            calls.append(True)
            raise RuntimeError("injected queue rejection")
        monkeypatch.setattr(manager._pool, "submit", fail)
        with pytest.raises(RuntimeError, match="queue rejection"):
            manager._retry_anomaly_search("root", idempotency_key="queue-test")
        run, replayed = manager._retry_anomaly_search("root", idempotency_key="queue-test")
        assert replayed and run["status"] == "failed" and len(calls) == 1
        assert repo.get_run("root")[EXECUTION_FIELD] is None
        assert run["anomaly_search_dispatch"]["state"] == "closed_without_start"
        assert "anomaly_search_recovery_settlement" not in run
        assert run["job_id"] not in manager._futures
        assert run["job_id"] not in manager._cancel_tokens
    finally:
        manager.shutdown()


@pytest.mark.parametrize("invalid", ["missing_validation", "checksum"])
def test_new_search_rejects_before_reservation_or_queue(tmp_path, monkeypatch, invalid, simulated_runtime):
    path = tmp_path / "rejected.npz"
    arrays = _dataset(path)
    if invalid == "checksum":
        arrays["validation_windows"] = np.zeros((3, 8, 3))
    np.savez(path, **arrays)
    order = _request(path)
    order.update(order_id="rejected", delivery_options={})
    artifact = order["data_bindings"]["detector.training_data"]
    artifact["metadata"]["contract_id"] = "window-anomaly-search-v1"
    artifact["checksum"] = "sha256:" + ("0" * 64 if invalid == "checksum" else hashlib.sha256(path.read_bytes()).hexdigest())
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"] = dict(
        search_space={"lr": [.001]}, max_trials=1, timeout_seconds=30, seed=1)
    manager = JobManager(tmp_path / "jobs")
    try:
        def forbidden(*args, **kwargs):
            raise AssertionError("invalid data cannot enqueue")
        monkeypatch.setattr(manager._pool, "submit", forbidden)
        with pytest.raises(ValueError, match="preflight failed"):
            manager._submit_anomaly_search(order, idempotency_key="rejected")
        assert manager._orders.get("rejected") is None
        assert manager._jobs == {}
    finally:
        manager.shutdown()


def test_queued_cancel_releases_only_unstarted_search(tmp_path, monkeypatch, simulated_runtime):
    from threading import Event

    from dsnnml.service import anomaly_search_lifecycle as lifecycle
    from tests.service.test_anomaly_retry_reservation import evidence
    _, records = prepared(tmp_path)
    manager = JobManager(tmp_path)
    release = Event()
    try:
        repo = manager._orders
        repo.reserve(order=records["root"]["order"], job_id="root", request_fingerprint="test", idempotency_key=None)
        repo.upsert_run(records["root"]["run"])
        proof = evidence(repo)
        def reserve(repository, jobs_root, source_id, initial):
            run, replayed = repository.reserve_retry(source=repository.get_run_with_order(source_id),
                initial_run=initial, anomaly_recovery=proof)
            return {"run": run, "replayed": replayed}
        monkeypatch.setattr(lifecycle, "reserve_anomaly_retry", reserve)
        # Occupy the real single-worker pool so the search future remains queued.
        blocker = manager._pool.submit(release.wait, 30)
        run, _ = manager._retry_anomaly_search("root", idempotency_key="cancel-queued")
        with manager._lock:
            future = manager._futures[run["job_id"]]
        manager.cancel(run["job_id"], reason="test queue cancellation")
        assert future.cancelled()
        assert repo.get_run(run["job_id"])["status"] == "canceled"
        assert repo.get_run(run["job_id"])["anomaly_search_dispatch"]["state"] == "closed_without_start"
        assert repo.get_run("root")[EXECUTION_FIELD] is None
        assert repo.get_run("root")[FIELD] == proof["budget"]
        assert not (tmp_path / run["job_id"] / "anomaly-search").exists()
        release.set()
        blocker.result(timeout=5)
    finally:
        release.set()
        manager.shutdown()


@pytest.mark.parametrize("after_dispatch", [False, True])
def test_running_future_canceled_before_dispatch_cannot_start(tmp_path, monkeypatch, after_dispatch, simulated_runtime):
    """Future is running, but the persistent algorithm dispatch gate is pending."""
    from threading import Event

    from dsnnml.service import anomaly_search_lifecycle as lifecycle
    from tests.service.test_anomaly_retry_reservation import evidence
    _, records = prepared(tmp_path)
    manager = JobManager(tmp_path)
    entered, release = Event(), Event()
    method = "_invoke_runner" if after_dispatch else "_run"
    original_run = getattr(manager, method)
    def hold_before_dispatch(*args, **kwargs):
        entered.set()
        if not release.wait(15):
            raise AssertionError("test did not release dispatch")
        if after_dispatch:
            args[0].cancellation_token.raise_if_requested("before_test_runner")
        return original_run(*args, **kwargs)
    try:
        repo = manager._orders
        repo.reserve(order=records["root"]["order"], job_id="root", request_fingerprint="test", idempotency_key=None)
        repo.upsert_run(records["root"]["run"])
        proof = evidence(repo)
        def reserve(repository, jobs_root, source_id, initial):
            run, replayed = repository.reserve_retry(source=repository.get_run_with_order(source_id),
                initial_run=initial, anomaly_recovery=proof)
            return {"run": run, "replayed": replayed}
        monkeypatch.setattr(lifecycle, "reserve_anomaly_retry", reserve)
        monkeypatch.setattr(manager, method, hold_before_dispatch)
        run, _ = manager._retry_anomaly_search("root", idempotency_key="cancel-before-dispatch")
        assert entered.wait(5)
        identifier = run["job_id"]
        with manager._lock:
            future = manager._futures[identifier]
        assert future.running()
        assert repo.get_run(identifier)["anomaly_search_dispatch"]["state"] == ("started" if after_dispatch else "pending")
        manager.cancel(identifier, reason="cancel running future before dispatch")
        assert not future.cancelled()
        assert repo.get_run(identifier)["status"] == "canceling"
        assert repo.get_run("root")[EXECUTION_FIELD] is not None
        release.set()
        future.result(timeout=10)
        final = repo.get_run(identifier)
        assert final["status"] == "canceled"
        expected = (dict(schema_version="1.0", state="closed_before_node") if after_dispatch else
                    dict(schema_version="1.0", state="closed_without_start", reason="canceled_before_start"))
        assert final["anomaly_search_dispatch"] == expected
        assert repo.get_run("root")[EXECUTION_FIELD] is None
        assert repo.get_run("root")[FIELD] == proof["budget"]
        assert not (tmp_path / identifier / "anomaly-search").exists()
        assert not (tmp_path / identifier / "supervised-anomaly-cancel.json").exists()
        from dsnnml.service.anomaly_search_dispatch import transition_dispatch
        assert transition_dispatch(repo, identifier, start=True) is False
        assert manager._futures.get(identifier) is None
        assert manager._cancel_tokens.get(identifier) is None
    finally:
        release.set()
        manager.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="owned Windows Job evidence only")
def test_manager_reserves_enqueues_once_and_persists_terminal_run(tmp_path):
    _, records = prepared(tmp_path)
    manager = JobManager(tmp_path)
    try:
        repo = manager._orders
        order = records["root"]["order"]
        order["data_bindings"]["detector.training_data"]["metadata"]["contract_id"] = "window-anomaly-search-v1"
        (tmp_path / "root/order.json").write_text(json.dumps(order), encoding="utf-8")
        repo.reserve(order=order, job_id="root", request_fingerprint="manager-search-test", idempotency_key=None)
        repo.upsert_run(records["root"]["run"])
        path = tmp_path / "not-opened.npz"
        arrays = _dataset(path)
        arrays["validation_windows"] = np.zeros((3, 8, 3), dtype=np.float32)
        np.savez(path, **arrays)
        source = reconstruct_anomaly_search_contexts(repo, tmp_path, "root", source_only=True)["contexts"]["root"]
        request = NodeExecutionRequest(request_id=source.request_id, envelope=source.envelope, runtime=source.runtime)
        registry = NodeRunnerRegistry()
        registry.register(FunctionNodeRunner(source.component, train_one_epoch_then_fail))
        with pytest.raises(NodeExecutionError, match="trained one epoch"):
            NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
                registry, request, observer=StageManifestStore(tmp_path / "root/stages"))
        run, replayed = manager._retry_anomaly_search("root", idempotency_key="manager-one")
        assert not replayed
        identifier = run["job_id"]
        # Wait for the actual queued future, not polling a status file.
        with manager._lock:
            future = manager._futures.get(identifier)
        if future is not None:
            future.result(timeout=45)
        actual = repo.get_run(identifier)
        assert actual["status"] == "succeeded", actual.get("error")
        assert actual["anomaly_search_recovery_settlement"]["outcome"] == "succeeded"
        assert repo.get_run("root")[EXECUTION_FIELD] is None
        charge = repo.get_run("root")[FIELD]
        again, replayed = manager._retry_anomaly_search("root", idempotency_key="manager-one")
        assert replayed and again["job_id"] == identifier and again["status"] == "succeeded"
        assert repo.get_run("root")[FIELD] == charge
        assert (tmp_path / identifier / "onnx/blackbox_step.onnx").is_file()
    finally:
        manager.shutdown()
