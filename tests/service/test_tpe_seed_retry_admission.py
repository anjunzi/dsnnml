"""Internal registration controls with stubbed source/data observations, no training."""

import hashlib
import os
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pytest

from dsnnml.service.job_manager import JobManager
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_retry_admission import register_seeded_retry
from tests.service.test_tpe_seed_root_execution import registered_root


@pytest.fixture
def configured(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    repository = registered_root(tmp_path)
    repository.upsert_run({**repository.get_run("run"), "status": "failed"})
    calls = []
    monkeypatch.setattr("dsnnml.service.tpe_admission.require_tpe_runtime", lambda *a: {})
    monkeypatch.setattr("dsnnml.service.tpe_seed_root_failure.inspect_closed_seeded_retry_source",
                        lambda *a, **k: {"stubbed_closure": True})

    def inspect(manager, order, **kwargs):
        calls.append(kwargs)
        assert kwargs["_seeded"] is True and kwargs["allowed_roots"]
        compiled = prepare_seeded_tpe_order(order, tmp_path, "preview")
        return dict(contract="cnn-seeded-tpe-order-v1", data_validation="observed_valid",
                    dataset_sha256=order["data_bindings"]["cnn.training_data"]["checksum"][7:],
                    order_fingerprint=compiled["order_fingerprint"], dispatch_authorized=False)

    monkeypatch.setattr("dsnnml.service.tpe_data_preview.inspect_isolated", inspect)
    monkeypatch.setattr(manager, "_enqueue_run", lambda *a, **k: pytest.fail("registration dispatched"))
    try:
        yield manager, calls
    finally:
        manager.shutdown()


def test_concurrent_same_key_registers_one_clean_child_without_dispatch(configured, tmp_path):
    manager, calls = configured
    before = manager._orders.get_run_with_order("run")
    def submit():
        return register_seeded_retry(manager, "run", idempotency_key="one", allowed_roots=[tmp_path])
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: submit(), range(2)))
    assert sorted(replayed for _, replayed in results) == [False, True]
    child = results[0][0]
    assert child == results[1][0] and child["status"] == "pending" and child["attempt"] == 2
    assert not any(k.startswith("tpe_") for k in child)
    assert len(calls) == 1 and len(manager._orders.list_runs()) == 2
    assert not (tmp_path / child["job_id"]).exists() and not manager._futures
    assert manager._orders.get_run_with_order("run") == before
    with pytest.raises(OrderConflictError):
        register_seeded_retry(manager, "run", idempotency_key="one", reason="changed", allowed_roots=[tmp_path])
    with pytest.raises(OrderConflictError):
        register_seeded_retry(manager, "run", idempotency_key="two", allowed_roots=[tmp_path])
    assert len(manager._orders.list_runs()) == 2


@pytest.mark.parametrize("fault", ["orphan", "closure", "changed_closure", "observation", "changed_source"])
def test_rejection_preserves_source_and_never_registers(configured, tmp_path, monkeypatch, fault):
    manager, calls = configured
    before = manager._orders.get_run_with_order("run")
    if fault == "orphan":
        (tmp_path / ("retry-" + hashlib.sha256(b"run\0one").hexdigest()[:20])).mkdir()
    elif fault == "closure":
        def reject(*args, **kwargs):
            raise ValueError("closure rejected")
        monkeypatch.setattr("dsnnml.service.tpe_seed_root_failure.inspect_closed_seeded_retry_source", reject)
    elif fault == "changed_closure":
        versions = iter([{"v": 1}, {"v": 2}])
        monkeypatch.setattr("dsnnml.service.tpe_seed_root_failure.inspect_closed_seeded_retry_source",
                            lambda *a, **k: next(versions))
    elif fault == "observation":
        monkeypatch.setattr("dsnnml.service.tpe_data_preview.inspect_isolated", lambda *a, **k: {})
    else:
        def mutate(*args, **kwargs):
            manager._orders.upsert_run({**before["run"], "note": "concurrent change"})
            return {"stubbed_closure": True}
        monkeypatch.setattr("dsnnml.service.tpe_seed_root_failure.inspect_closed_seeded_retry_source", mutate)
    with pytest.raises((ValueError, OrderConflictError)):
        register_seeded_retry(manager, "run", idempotency_key="one", allowed_roots=[tmp_path])
    assert len(manager._orders.list_runs()) == 1 and not manager._futures
    if fault != "changed_source":
        assert manager._orders.get_run_with_order("run") == before


@pytest.mark.parametrize("key,reason,roots", [("", "", True), (" ", "", True),
    ("x" * 129, "", True), ("one", "x" * 501, True), ("one", "", False)])
def test_invalid_request_never_observes(configured, tmp_path, key, reason, roots):
    manager, calls = configured
    with pytest.raises(ValueError):
        register_seeded_retry(manager, "run", idempotency_key=key, reason=reason,
                              allowed_roots=[tmp_path] if roots else [])
    assert not calls and len(manager._orders.list_runs()) == 1


def test_admission_expiry_after_observation_never_registers(configured, tmp_path, monkeypatch):
    from dsnnml.service import tpe_data_preview

    manager, calls = configured
    observe = tpe_data_preview.inspect_isolated
    tokens = []
    def closure(*args, **kwargs):
        tokens.append(kwargs["cancellation_token"])
        return {"stubbed_closure": True}
    monkeypatch.setattr("dsnnml.service.tpe_seed_root_failure.inspect_closed_seeded_retry_source", closure)
    def expire(*args, **kwargs):
        assert 0 < kwargs["timeout_seconds"] <= 30
        result = observe(*args, **kwargs)
        tokens[0].seconds = 0
        return result
    monkeypatch.setattr(tpe_data_preview, "inspect_isolated", expire)
    with pytest.raises(TimeoutError):
        register_seeded_retry(manager, "run", idempotency_key="expired", allowed_roots=[tmp_path])
    assert len(calls) == 1 and len(manager._orders.list_runs()) == 1
    assert not manager._futures


@pytest.mark.parametrize("fault", ["insert_rollback", "response_lost", "normal"])
def test_registration_restart_preserves_pending_and_never_redispatches(configured, tmp_path, monkeypatch, fault):
    from tests.service.test_cnn_progress_inspection import _files

    manager, calls = configured
    source, files = manager._orders.get_run_with_order("run"), _files(tmp_path / "run")
    repository = manager._orders
    def submit(owner):
        return register_seeded_retry(owner, "run", idempotency_key="restart", allowed_roots=[tmp_path])
    if fault == "insert_rollback":
        original = repository._upsert_run
        def fail_after_insert(connection, value):
            original(connection, value)
            raise sqlite3.OperationalError("simulated rollback before commit")
        with monkeypatch.context() as scoped:
            scoped.setattr(repository, "_upsert_run", fail_after_insert)
            with pytest.raises(sqlite3.OperationalError):
                submit(manager)
        assert len(repository.list_runs()) == 1
    elif fault == "response_lost":
        original = repository.reserve_retry
        def lose_response(**kwargs):
            original(**kwargs)
            raise OSError("simulated response lost after commit")
        with monkeypatch.context() as scoped:
            scoped.setattr(repository, "reserve_retry", lose_response)
            with pytest.raises(OSError):
                submit(manager)
        assert len(repository.list_runs()) == 2
    else:
        child, replayed = submit(manager)
        assert not replayed
    count = len(calls)
    manager.shutdown()
    restarted = JobManager(tmp_path)
    try:
        monkeypatch.setattr(restarted, "_enqueue_run", lambda *a, **k: pytest.fail("restart replay dispatched"))
        if fault != "insert_rollback":
            monkeypatch.setattr("dsnnml.service.tpe_data_preview.inspect_isolated",
                                lambda *a, **k: pytest.fail("committed replay repeated data observation"))
        child, replayed = submit(restarted)
        assert replayed is (fault != "insert_rollback")
        assert len(calls) == count + (1 if fault == "insert_rollback" else 0)
        assert child["status"] == "pending" and len(repository.list_runs()) == 2
        assert restarted.get(child["job_id"]) == child
        assert restarted.runtime_observation(child["job_id"])["coordination_required"]
        assert not restarted._futures and not restarted._cancel_tokens
        assert not (tmp_path / child["job_id"]).exists()
        assert repository.get_run_with_order("run") == source and _files(tmp_path / "run") == files
        with pytest.raises(OrderConflictError):
            register_seeded_retry(restarted, "run", idempotency_key="restart", reason="different",
                                  allowed_roots=[tmp_path])
    finally:
        restarted.shutdown()


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU failure and isolated data observation")
def test_real_closed_source_and_data_register_pending_child_only(tmp_path, monkeypatch):
    from dsnnml.service import tpe_seed_root_execution as execution
    from dsnnml.service.node_runner import NodeExecutionError
    from dsnnml.service.tpe_queue import prepare_queued_seeded_retry, transition_queued_seeded_retry
    from dsnnml.service.tpe_seed_root_failure import close_seeded_root_training_failure
    from tests.service.test_cnn_progress_inspection import _files
    from tests.service.test_tpe_seed_root_retry_bridge import _partial_actual_root

    manager = JobManager(tmp_path)
    try:
        repository = registered_root(tmp_path)
        monkeypatch.setattr(execution, "_seeded_root_worker", _partial_actual_root)
        with pytest.raises(NodeExecutionError, match="actual root partial seed failure"):
            execution.execute_owned_seeded_root(repository, tmp_path, "run")
        close_seeded_root_training_failure(repository, tmp_path, "run", error="actual root failure")
        before, files = repository.get_run_with_order("run"), _files(tmp_path / "run")
        monkeypatch.setattr(manager, "_enqueue_run", lambda *a, **k: pytest.fail("registration dispatched"))
        child, replayed = register_seeded_retry(manager, "run", idempotency_key="real", allowed_roots=[tmp_path])
        assert not replayed and child["status"] == "pending" and child["attempt"] == 2
        assert not (tmp_path / child["job_id"]).exists() and not manager._futures
        monkeypatch.setattr("dsnnml.service.tpe_data_preview.inspect_isolated",
                            lambda *a, **k: pytest.fail("replay observed data"))
        monkeypatch.setattr("dsnnml.service.tpe_seed_root_failure.inspect_closed_seeded_retry_source",
                            lambda *a, **k: pytest.fail("replay reopened closure"))
        assert register_seeded_retry(manager, "run", idempotency_key="real", allowed_roots=[tmp_path]) == (child, True)
        assert repository.get_run_with_order("run") == before and _files(tmp_path / "run") == files
        assert len(repository.list_runs()) == 2
        prepared = prepare_queued_seeded_retry(repository, tmp_path, child["job_id"])
        assert not prepared["dispatch_authorized"] and not prepared["reused"]
        assert prepare_queued_seeded_retry(repository, tmp_path, child["job_id"])["reused"]
        queued = transition_queued_seeded_retry(repository, tmp_path, child["job_id"], start=True)
        assert queued["dispatch_authorized"] and queued["run"]["status"] == "running"
        assert not transition_queued_seeded_retry(repository, tmp_path, child["job_id"], start=True)["dispatch_authorized"]
        assert not manager._futures and not manager._cancel_tokens
        assert repository.get_run_with_order("run") == before and _files(tmp_path / "run") == files
    finally:
        manager.shutdown()
