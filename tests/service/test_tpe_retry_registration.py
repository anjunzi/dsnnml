"""Actual SQLite transactions; registration alone is never execution approval."""

import hashlib
from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from dsnnml.service.order_repository import (
    OrderConflictError,
    ProductionOrderRepository,
    _fingerprint,
)
from dsnnml.service.tpe_order_contract import CONTRACT, SEEDED_CONTRACT


@pytest.fixture(params=[CONTRACT, SEEDED_CONTRACT], autouse=True)
def registration_contract(request, monkeypatch):
    # Parameterize only this module's synthetic root fixture, not production.
    monkeypatch.setitem(globals(), "CONTRACT", request.param)


def root(repository):
    # Only repository atomicity is in scope; algorithm order compilation has its
    # own real-data tests and must occur before production admission.
    order = {"order_id": "order", "delivery_options": {}}
    run = {"job_id": "root", "order_id": "order", "device": "cpu", "status": "pending",
           "delivery_options": {}, "internal_execution_contract": CONTRACT, "source_job_id": "",
           "root_job_id": "root", "attempt": 1}
    repository.reserve(order=order, job_id="root", request_fingerprint="test-only-repository-scope",
                       idempotency_key=None, initial_run=run)
    repository.upsert_run({**run, "status": "failed"})
    return repository.get_run_with_order("root")


def child(source, key):
    source_id = source["run"]["job_id"]
    configuration = {name: value for name, value in source["run"].items()
                     if not name.startswith("tpe_") and name not in {"finished_at", "error"}}
    return {**configuration, "job_id": "retry-" + hashlib.sha256(f"{source_id}\0{key}".encode()).hexdigest()[:20],
            "source_job_id": source_id, "status": "pending", "attempt": source["run"]["attempt"] + 1,
            "retry_reason": "continue", "retry_idempotency_key": key,
            "retry_request_fingerprint": _fingerprint({"source_job_id": source_id, "reason": "continue"})}


@pytest.mark.parametrize("field", ["tpe_recovery_reservation", "tpe_retry_preparation_success",
                                   "tpe_retry_preparation_settlement", "tpe_supervised_settlement",
                                   "tpe_publication", "tpe_completion", "tpe_unknown_claim"])
@pytest.mark.parametrize("replay", [False, True])
def test_registration_rejects_carried_execution_claims_before_writing(tmp_path, field, replay):
    repository = ProductionOrderRepository(tmp_path)
    source = root(repository)
    proposal = child(source, "clean")
    if replay:
        repository.reserve_retry(source=source, initial_run=proposal)
    before = repository.get("order")
    with pytest.raises(ValueError, match="prior execution state"):
        repository.reserve_retry(source=source, initial_run={**proposal, field: {"forged_or_copied": True}})
    assert repository.get("order") == before and repository.get_run_with_order("root") == source
    if not replay:
        assert repository.get_run(proposal["job_id"]) is None


def test_real_registration_is_idempotent_and_rejects_sibling(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    source = root(repository)
    proposal = child(source, "one")
    result, replayed = repository.reserve_retry(source=source, initial_run=proposal)
    assert result == proposal and not replayed
    assert repository.reserve_retry(source=source, initial_run=proposal) == (proposal, True)
    with pytest.raises(OrderConflictError, match="another registered attempt"):
        repository.reserve_retry(source=source, initial_run=child(source, "two"))
    assert len(repository.get("order")["job_ids"]) == 2


@pytest.mark.parametrize("status", ["pending", "running", "failed", "canceled", "succeeded"])
def test_even_terminal_sibling_is_not_an_unused_permission(tmp_path, status):
    repository = ProductionOrderRepository(tmp_path)
    source = root(repository)
    first = child(source, "first")
    repository.reserve_retry(source=source, initial_run=first)
    if status == "succeeded":
        with pytest.raises(OrderConflictError, match="owning completion"):
            repository.upsert_run({**first, "status": status})
        with repository._connect() as connection:
            repository._upsert_run(connection, {**first, "status": status})
    else:
        repository.upsert_run({**first, "status": status})
    with pytest.raises(OrderConflictError):
        repository.reserve_retry(source=source, initial_run=child(source, "fork"))


def test_direct_failed_child_can_continue_without_branching_ancestor(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    source = root(repository)
    first = child(source, "first")
    repository.reserve_retry(source=source, initial_run=first)
    repository.upsert_run({**first, "status": "failed"})
    direct = repository.get_run_with_order(first["job_id"])
    second = child(direct, "second")
    actual, replayed = repository.reserve_retry(source=direct, initial_run=second)
    assert actual["attempt"] == 3 and not replayed
    with pytest.raises(OrderConflictError):
        repository.reserve_retry(source=source, initial_run=child(source, "old-root-fork"))


def test_two_connections_can_register_only_one_child(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    other = ProductionOrderRepository(tmp_path)
    source = root(repository)
    start = Barrier(2)
    def submit(repo, key):
        start.wait(timeout=10)
        try:
            result, replayed = repo.reserve_retry(source=source, initial_run=child(source, key))
            return result["job_id"]
        except OrderConflictError:
            return "conflict"
    with ThreadPoolExecutor(max_workers=2) as pool:
        tasks = [pool.submit(submit, repo, key) for repo, key in ((repository, "one"), (other, "two"))]
        results = [task.result(timeout=15) for task in tasks]
    assert results.count("conflict") == 1 and len(repository.get("order")["job_ids"]) == 2


def test_contract_cannot_disappear_on_registration_or_replay(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    source = root(repository)
    first = child(source, "one")
    with pytest.raises(ValueError, match="contract"):
        repository.reserve_retry(source=source, initial_run={**first, "internal_execution_contract": ""})
    repository.reserve_retry(source=source, initial_run=first)
    with pytest.raises(ValueError, match="contract"):
        repository.reserve_retry(source=source, initial_run={**first, "internal_execution_contract": ""})


def test_ordinary_retry_branch_behavior_is_unchanged(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    source = root(repository)
    ordinary = {**source["run"], "internal_execution_contract": ""}
    repository.upsert_run(ordinary)
    source = repository.get_run_with_order("root")
    for key in ("one", "two"):
        repository.reserve_retry(source=source, initial_run=child(source, key))
    assert len(repository.get("order")["job_ids"]) == 3


def test_failed_insert_rolls_back_without_consuming_registration(tmp_path, monkeypatch):
    import sqlite3

    repository = ProductionOrderRepository(tmp_path)
    source = root(repository)
    proposal = child(source, "one")
    original = repository._upsert_run
    def fail(*args, **kwargs):
        raise sqlite3.OperationalError("simulated insert failure")
    monkeypatch.setattr(repository, "_upsert_run", fail)
    with pytest.raises(sqlite3.OperationalError):
        repository.reserve_retry(source=source, initial_run=proposal)
    assert repository.get("order")["job_ids"] == ["root"]
    monkeypatch.setattr(repository, "_upsert_run", original)
    assert repository.reserve_retry(source=source, initial_run=proposal) == (proposal, False)


def test_zero_based_attempt_cannot_enter_existing_retry_transaction(tmp_path):
    repository = ProductionOrderRepository(tmp_path)
    source = root(repository)
    repository.upsert_run({**source["run"], "attempt": 0})
    source = repository.get_run_with_order("root")
    with pytest.raises(ValueError, match="lineage"):
        repository.reserve_retry(source=source, initial_run=child(source, "zero-based"))
    assert repository.get("order")["job_ids"] == ["root"]
