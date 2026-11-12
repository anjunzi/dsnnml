"""Small SQLite admission transactions; no model, device or worker execution."""

import hashlib
import json
import sqlite3
import threading
from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest

from dsnnml.service.order_repository import (
    AuthorityChangedError,
    OrderConflictError,
    ProductionOrderRepository,
)


def record(repo, name, status):
    order = {"order_id": name + "-order", "recipe_snapshot": {"nodes": [], "edges": []}}
    info = {"job_id": name, "order_id": order["order_id"], "status": "pending", "device": "cpu",
            "delivery_options": {}, "attempt": 1, "root_job_id": name}
    repo.reserve(order=order, job_id=name, request_fingerprint="fp-" + name, idempotency_key=None, initial_run=info)
    repo.upsert_run({**info, "status": status})
    return repo.get_run_with_order(name)


@pytest.fixture
def case(tmp_path):
    repo = ProductionOrderRepository(tmp_path)
    return repo, record(repo, "parent", "succeeded"), record(repo, "source", "failed")


def retry(source, key="retry-key", reason="same request"):
    previous = source["run"]
    source_id = previous["job_id"]
    job_id = "retry-" + hashlib.sha256(f"{source_id}\0{key}".encode()).hexdigest()[:20] if key else "unkeyed"
    fingerprint = hashlib.sha256(json.dumps({"source_job_id": source_id, "reason": reason},
        ensure_ascii=False, sort_keys=True, separators=(",", ":")).encode()).hexdigest()
    return {**previous, "job_id": job_id, "status": "pending", "source_job_id": source_id,
            "attempt": previous["attempt"] + 1, "retry_idempotency_key": key, "retry_reason": reason,
            "retry_request_fingerprint": fingerprint, "submitted_at": "2026-09-28T00:00:00+08:00"}


def submit(repo, parent, **changes):
    order = {"order_id": "candidate-order"}
    args = dict(order=order, job_id="candidate", request_fingerprint="candidate-fp", idempotency_key="candidate-key",
        initial_run={"job_id": "candidate", "order_id": order["order_id"], "status": "pending"},
        authority_observations=(parent,))
    args.update(changes)
    return repo.reserve(**args)


@pytest.mark.parametrize("change", ["run", "order", "missing_run", "missing_order"])
@pytest.mark.parametrize("operation", ["submit", "retry"])
def test_stale_authority_aborts_without_partial_writes(case, operation, change):
    repo, parent, source = case
    if change == "run":
        repo.upsert_run({**parent["run"], "status": "failed"})
    else:
        with repo._connect() as connection:
            if change == "order":
                connection.execute("UPDATE production_orders SET order_json = ? WHERE order_id = ?",
                    (json.dumps({**parent["order"], "name": "changed"}), "parent-order"))
            elif change == "missing_run":
                connection.execute("DELETE FROM training_runs WHERE job_id = 'parent'")
            else:
                connection.execute("DELETE FROM production_orders WHERE order_id = 'parent-order'")
    before = repo.list(), repo.list_runs()
    with pytest.raises(AuthorityChangedError):
        if operation == "submit":
            submit(repo, parent)
        else:
            repo.reserve_retry(source=source, initial_run=retry(source), authority_observations=(parent,))
    assert (repo.list(), repo.list_runs()) == before


@pytest.mark.parametrize("operation", ["submit", "retry"])
def test_failure_rolls_back_and_same_request_can_succeed(case, monkeypatch, operation):
    repo, parent, source = case
    before = repo.list(), repo.list_runs()

    def invoke():
        return (submit(repo, parent) if operation == "submit" else
            repo.reserve_retry(source=source, initial_run=retry(source), authority_observations=(parent,)))

    original = repo._upsert_run

    def fail_after_insert(*args):
        original(*args)
        raise sqlite3.OperationalError("simulated transaction failure")

    with monkeypatch.context() as patch:
        patch.setattr(repo, "_upsert_run", fail_after_insert)
        with pytest.raises(sqlite3.OperationalError):
            invoke()
    assert (repo.list(), repo.list_runs()) == before
    assert invoke()[1] is False
    assert invoke()[1] is True


@pytest.mark.parametrize("operation", ["submit", "retry"])
def test_concurrent_repository_instances_reserve_once(case, operation):
    repo, parent, source = case
    other = ProductionOrderRepository(repo.jobs_dir)
    barrier = threading.Barrier(2)

    def invoke(repository):
        barrier.wait(timeout=5)
        if operation == "submit":
            return submit(repository, parent)
        return repository.reserve_retry(source=source, initial_run=retry(source), authority_observations=(parent,))

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(invoke, (repo, other)))
    assert sorted(replayed for _, replayed in results) == [False, True]
    assert len(repo.list_runs()) == 3
    assert len(repo.list()) == (3 if operation == "submit" else 2)


def test_retry_replay_returns_current_state_without_overwriting(case):
    repo, parent, source = case
    proposed = retry(source)
    actual, replayed = repo.reserve_retry(source=source, initial_run=proposed, authority_observations=(parent,))
    assert not replayed
    done = {**actual, "status": "succeeded", "summary": {"verified": True}}
    repo.upsert_run(done)
    replay, replayed = repo.reserve_retry(source=source, initial_run={**proposed, "submitted_at": "later"},
        authority_observations=(parent,))
    assert replayed and replay == done
    replay["status"] = "failed"
    assert repo.get_run(proposed["job_id"]) == done
    assert repo.get_run_with_order("source") == source
    with pytest.raises(OrderConflictError):
        repo.reserve_retry(source=source, initial_run=retry(source, reason="different"), authority_observations=(parent,))


@pytest.mark.parametrize("operation", ["submit", "retry"])
def test_replay_still_rechecks_authority(case, operation):
    repo, parent, source = case

    def invoke():
        return (submit(repo, parent) if operation == "submit" else
            repo.reserve_retry(source=source, initial_run=retry(source), authority_observations=(parent,)))

    invoke()
    repo.upsert_run({**parent["run"], "status": "failed"})
    with pytest.raises(AuthorityChangedError):
        invoke()
    assert len(repo.list_runs()) == 3


@pytest.mark.parametrize("change", ["source_state", "source_order", "device", "options", "attempt_bool",
    "attempt", "root", "job_id", "source_job_id", "status", "order_id", "fingerprint", "key"])
def test_retry_rejects_invalid_identity_without_writes(case, change):
    repo, parent, source = case
    proposed = retry(source)
    expected = deepcopy(source)
    if change == "source_state":
        repo.upsert_run({**source["run"], "status": "running"})
    elif change == "source_order":
        expected["order"]["name"] = "forged"
    else:
        field, value = {"device": ("device", "cuda:0"), "options": ("delivery_options", {"onnx_simplify": True}),
            "attempt_bool": ("attempt", True), "attempt": ("attempt", 9), "root": ("root_job_id", "other"),
            "job_id": ("job_id", "source"), "source_job_id": ("source_job_id", "parent"),
            "status": ("status", "running"), "order_id": ("order_id", "parent-order"),
            "fingerprint": ("retry_request_fingerprint", "bad"), "key": ("retry_idempotency_key", "different")}[change]
        proposed[field] = value
    before = repo.list(), repo.list_runs()
    with pytest.raises(ValueError):
        repo.reserve_retry(source=expected, initial_run=proposed, authority_observations=(parent,))
    assert (repo.list(), repo.list_runs()) == before


def test_direct_retry_of_retry_keeps_order_and_root(case):
    repo, parent, source = case
    first, _ = repo.reserve_retry(source=source, initial_run=retry(source), authority_observations=(parent,))
    repo.upsert_run({**first, "status": "failed"})
    direct = repo.get_run_with_order(first["job_id"])
    second, replayed = repo.reserve_retry(source=direct, initial_run=retry(direct), authority_observations=(parent,))
    assert not replayed and second["attempt"] == 3 and second["root_job_id"] == "source"
    assert second["source_job_id"] == first["job_id"] and second["order_id"] == "source-order"
    assert len(repo.list()) == 2


def test_no_key_collision_never_replays_or_overwrites(case):
    repo, parent, source = case
    proposed = retry(source, key="")
    repo.reserve_retry(source=source, initial_run=proposed, authority_observations=(parent,))
    with pytest.raises(OrderConflictError):
        repo.reserve_retry(source=source, initial_run=proposed, authority_observations=(parent,))
    assert repo.get_run(proposed["job_id"]) == proposed


@pytest.mark.parametrize("observations", [(), ({},), ({"run": {}, "order": {}},)])
def test_invalid_guards_do_not_disable_submit_protection(case, observations):
    repo, parent, _ = case
    with pytest.raises(ValueError):
        submit(repo, parent, authority_observations=observations)
    assert len(repo.list_runs()) == 2


def test_guards_require_atomic_initial_run_and_unique_ids(case):
    repo, parent, source = case
    with pytest.raises(ValueError):
        submit(repo, parent, initial_run=None)
    with pytest.raises(ValueError):
        submit(repo, parent, authority_observations=(parent, parent))
    with pytest.raises(ValueError):
        repo.reserve_retry(source=source, initial_run=retry(source), authority_observations=(source,))
    assert len(repo.list_runs()) == 2


@pytest.mark.parametrize("operation", ["submit", "retry"])
def test_writer_cannot_change_authority_between_compare_and_insert(case, monkeypatch, operation):
    repo, parent, source = case
    original = repo._assert_authority
    checked = []

    def compare_then_try_other_writer(connection, observations):
        original(connection, observations)
        # Two real SQLite connections, no training, timed sleeps or load test.
        with sqlite3.connect(repo.db_path, timeout=0) as competing:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                competing.execute("UPDATE training_runs SET status_json = '{}' WHERE job_id = 'parent'")
        checked.append(True)

    monkeypatch.setattr(repo, "_assert_authority", compare_then_try_other_writer)
    if operation == "submit":
        submit(repo, parent)
    else:
        repo.reserve_retry(source=source, initial_run=retry(source), authority_observations=(parent,))
    assert checked == [True] and repo.get_run_with_order("parent") == parent


@pytest.mark.parametrize("broken", ["missing", "different_order"])
def test_guarded_order_replay_rejects_orphaned_initial_run(case, broken):
    repo, parent, _ = case
    submit(repo, parent)
    if broken == "missing":
        with repo._connect() as connection:
            connection.execute("DELETE FROM training_runs WHERE job_id = 'candidate'")
    else:
        repo.upsert_run({"job_id": "candidate", "order_id": "parent-order", "status": "pending"})
    before = repo.list(), repo.list_runs()
    with pytest.raises(OrderConflictError):
        submit(repo, parent)
    assert (repo.list(), repo.list_runs()) == before
