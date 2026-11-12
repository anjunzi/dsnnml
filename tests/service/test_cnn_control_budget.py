"""Temporary existing-schema Run transactions only: no training or launch."""

from concurrent.futures import ThreadPoolExecutor
from copy import deepcopy

import pytest

from dsnnml.service.cnn_control_budget import (
    FIELD,
    reserve_control_budget,
    transition_control_budget,
)
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from tests.service.test_cnn_control_plan import fixture
from tests.service.test_cnn_control_preview import source


def setup(tmp_path):
    _, plan = source()
    context, _, _ = fixture()
    repo = ProductionOrderRepository(tmp_path)
    order = {"order_id": "order", "recipe_snapshot": {"nodes": [
        {"node_id": "cnn", "component": "CNNFieldEncoder", "parameters": context.parameters}]},
        "data_bindings": {"cnn.training_data": {"checksum": "test-only-not-opened"}}}
    repo.reserve(order=order, job_id="root", request_fingerprint="test-only", idempotency_key=None)
    repo.upsert_run({"job_id": "root", "root_job_id": "root", "order_id": "order", "attempt": 1, "status": "pending"})
    return repo, plan


def reserve(repo, plan, *, attempt="root", operation="op.1", seconds=10, total=30, digest="a" * 64):
    return reserve_control_budget(repo, "root", attempt, plan, total_seconds=total,
                                  operation_id=operation, request_sha256=digest, seconds=seconds)


def child(repo):
    root = repo.get_run("root")
    repo.upsert_run({**root, "status": "failed"})
    repo.upsert_run({"job_id": "retry", "root_job_id": "root", "source_job_id": "root",
                     "order_id": "order", "attempt": 2, "status": "pending"})


def test_reservation_replay_and_status_writers_cannot_reset_budget(tmp_path):
    repo, plan = setup(tmp_path)
    stale = repo.get_run("root")
    first = reserve(repo, plan)
    before = repo.get_run("root")[FIELD]
    assert before["charged_ms"] == 10000 and first["dispatch_authorized"] is False
    assert reserve(repo, plan)["replayed"] is True
    repo.upsert_run({**stale, FIELD: {"charged_ms": 0}})
    assert repo.get_run("root")[FIELD] == before
    assert transition_control_budget(repo, first, start=True)
    assert not transition_control_budget(repo, first, start=True)
    assert not transition_control_budget(repo, first, start=False)
    assert repo.get_run("root")[FIELD]["active"] == "op.1"


def test_unused_close_keeps_charge_and_retry_cannot_reset_total(tmp_path):
    repo, plan = setup(tmp_path)
    first = reserve(repo, plan)
    assert transition_control_budget(repo, first, start=False)
    assert not transition_control_budget(repo, first, start=True)
    child(repo)
    second = reserve(repo, plan, attempt="retry", operation="op.2", seconds=20)
    assert repo.get_run("root")[FIELD]["charged_ms"] == 30000
    assert second["replayed"] is False
    with pytest.raises(ValueError, match="ledger"):
        reserve(repo, plan, attempt="retry", operation="op.2", seconds=20, total=31)


def test_unknown_started_owner_blocks_retry_after_reopen(tmp_path):
    repo, plan = setup(tmp_path)
    first = reserve(repo, plan)
    transition_control_budget(repo, first, start=True)
    child(repo)
    reopened = ProductionOrderRepository(tmp_path)
    with pytest.raises(OrderConflictError, match="active owner"):
        reserve(reopened, plan, attempt="retry", operation="op.2")
    assert reopened.get_run("root")[FIELD]["charged_ms"] == 10000


def test_concurrent_start_and_close_have_only_one_winner(tmp_path):
    repo, plan = setup(tmp_path)
    reservation = reserve(repo, plan)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda start: transition_control_budget(repo, reservation, start=start), [True, False]))
    assert sorted(results) == [False, True]
    assert repo.get_run("root")[FIELD]["charged_ms"] == 10000


def test_concurrent_reservations_have_one_winner(tmp_path):
    repo, plan = setup(tmp_path)
    def claim(operation):
        try:
            return reserve(repo, plan, operation=operation)
        except OrderConflictError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(claim, ["one", "two"]))
    assert sum(item is not None for item in results) == 1
    assert repo.get_run("root")[FIELD]["charged_ms"] == 10000


@pytest.mark.parametrize("kwargs", [{"seconds": True}, {"total": float("inf")}, {"seconds": 0},
    {"seconds": 31}, {"digest": "bad"}, {"operation": "../outside"}])
def test_invalid_reservation_never_creates_ledger(tmp_path, kwargs):
    repo, plan = setup(tmp_path)
    before = repo.get_run("root")
    with pytest.raises(ValueError):
        reserve(repo, plan, **kwargs)
    assert repo.get_run("root") == before


@pytest.mark.parametrize("kwargs", [{"seconds": 11}, {"digest": "b" * 64}])
def test_idempotency_cannot_change_request_or_allowance(tmp_path, kwargs):
    repo, plan = setup(tmp_path)
    reserve(repo, plan)
    before = repo.get_run("root")
    with pytest.raises(OrderConflictError, match="idempotency"):
        reserve(repo, plan, **kwargs)
    assert repo.get_run("root") == before


def test_status_writer_cannot_inject_initial_budget(tmp_path):
    repo, _ = setup(tmp_path)
    repo.upsert_run({**repo.get_run("root"), FIELD: {"forged": True}})
    assert FIELD not in repo.get_run("root")


@pytest.mark.parametrize("fault", ["balance", "active", "total", "operation", "order"])
def test_corrupt_ledger_or_binding_cannot_start(tmp_path, fault):
    repo, plan = setup(tmp_path)
    reservation = reserve(repo, plan)
    root = deepcopy(repo.get_run("root"))
    ledger = root[FIELD]
    if fault == "balance":
        ledger["charged_ms"] = 0
    elif fault == "active":
        ledger["active"] = None
    elif fault == "total":
        ledger["binding"]["total_ms"] = True
    elif fault == "operation":
        ledger["operations"]["op.1"]["reserved_ms"] = True
    else:
        ledger["binding"]["order_sha256"] = "c" * 64
    with repo._connect() as connection:
        repo._upsert_run(connection, root)  # explicit corruption injection, not normal status API
    with pytest.raises(ValueError):
        transition_control_budget(repo, reservation, start=True)
    assert repo.get_run("root") == root


def test_retry_must_follow_failed_parent_and_remaining_balance(tmp_path):
    repo, plan = setup(tmp_path)
    first = reserve(repo, plan, seconds=25)
    transition_control_budget(repo, first, start=False)
    child(repo)
    with pytest.raises(TimeoutError):
        reserve(repo, plan, attempt="retry", operation="op.2", seconds=10)
    before = repo.get_run("root")[FIELD]
    repo.upsert_run({**repo.get_run("retry"), "source_job_id": "missing"})
    with pytest.raises(OrderConflictError, match="source"):
        reserve(repo, plan, attempt="retry", operation="op.2", seconds=5)
    assert repo.get_run("root")[FIELD] == before


@pytest.mark.parametrize("status", ["failed", "succeeded", "canceled"])
def test_terminal_replay_is_readonly_and_never_relaunches(tmp_path, status):
    repo, plan = setup(tmp_path)
    reservation = reserve(repo, plan)
    assert transition_control_budget(repo, reservation, start=True)
    repo.upsert_run({**repo.get_run("root"), "status": status})
    before = repo.get_run("root")
    repeated = reserve(repo, plan)
    assert repeated["replayed"] is True and repeated["dispatch_authorized"] is False
    assert not transition_control_budget(repo, repeated, start=True)
    with pytest.raises(OrderConflictError):
        reserve(repo, plan, operation="new-operation")
    assert repo.get_run("root") == before
