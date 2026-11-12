"""Persistent preview start/close arbitration; no subprocess or training."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from dsnnml.service.anomaly_preview_budget import (
    FIELD,
    PREVIEW_GATE_FIELD,
    reconcile_pending_preview,
    settle_preview_budget,
    transition_preview_start,
)
from dsnnml.service.job_manager import JobManager
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from tests.service.test_anomaly_preview_budget import reserve, setup


def test_closed_preview_cannot_launch_after_repository_reopen(tmp_path):
    repo = setup(tmp_path)
    reservation = reserve(repo)
    stale = repo.get_run("root")
    charged = stale[FIELD]["charged_seconds"]
    assert transition_preview_start(repo, reservation, start=False)
    repo.upsert_run(stale)
    reopened = ProductionOrderRepository(tmp_path)
    final = reopened.get_run("root")
    assert final[PREVIEW_GATE_FIELD]["state"] == "closed_without_start"
    assert final[FIELD]["charged_seconds"] == charged
    assert final[FIELD]["active"] is None and final[FIELD]["last"]["outcome"] == "failed"
    with pytest.raises(OrderConflictError):
        transition_preview_start(reopened, reservation, start=True)


def test_started_preview_cannot_be_released_as_unstarted(tmp_path):
    repo = setup(tmp_path)
    reservation = reserve(repo)
    assert transition_preview_start(repo, reservation, start=True)
    before = repo.get_run("root")
    assert not transition_preview_start(repo, reservation, start=False)
    assert repo.get_run("root") == before


def test_preview_launch_and_close_have_one_winner(tmp_path):
    repo = setup(tmp_path)
    reservation = reserve(repo)
    barrier = Barrier(2)
    def race(start):
        barrier.wait(timeout=5)
        try:
            return transition_preview_start(repo, reservation, start=start)
        except OrderConflictError:
            return False
    with ThreadPoolExecutor(max_workers=2) as pool:
        outcomes = list(pool.map(race, [True, False]))
    assert sum(outcomes) == 1
    final = repo.get_run("root")
    assert (final[FIELD]["active"] is not None) == outcomes[0]
    assert final[PREVIEW_GATE_FIELD]["state"] == ("started" if outcomes[0] else "closed_without_start")


@pytest.mark.parametrize("mode", ["pending", "started", "missing", "tampered"])
def test_manager_restart_closes_only_proven_pending_preview(tmp_path, mode):
    repo = setup(tmp_path)
    reservation = reserve(repo)
    if mode == "started":
        assert transition_preview_start(repo, reservation, start=True)
    elif mode in {"missing", "tampered"}:
        with repo._connect() as connection:
            root = repo._run_with_order(connection, "root")["run"]
            if mode == "missing":
                root.pop(PREVIEW_GATE_FIELD)
            else:
                root[PREVIEW_GATE_FIELD]["operation_id"] = "different"
            repo._upsert_run(connection, root)
    before = repo.get_run("root")
    manager = JobManager(tmp_path)
    try:
        final = repo.get_run("root")
        if mode == "pending":
            assert final[PREVIEW_GATE_FIELD]["state"] == "closed_without_start"
            assert final[FIELD]["active"] is None
            assert final[FIELD]["charged_seconds"] == before[FIELD]["charged_seconds"]
            assert final["status"] == "failed"
            with pytest.raises(OrderConflictError):
                transition_preview_start(repo, reservation, start=True)
        else:
            assert final == before
        manager._recover_orphans()
        assert repo.get_run("root") == final and manager._futures == {}
    finally:
        manager.shutdown()


def test_pending_scan_cannot_close_changed_snapshot(tmp_path):
    repo = setup(tmp_path)
    reserve(repo)
    observed = repo.get_run("root")
    current = {**observed, "concurrent_marker": "new observation"}
    repo.upsert_run(current)
    assert not reconcile_pending_preview(repo, observed)
    assert repo.get_run("root") == current


@pytest.mark.parametrize("action", ["start", "close", "settle"])
@pytest.mark.parametrize("damage", ["schema", "extra_gate", "total", "missing_total", "charge", "seconds", "source"])
def test_invalid_persisted_preview_cannot_transition(tmp_path, action, damage):
    repo = setup(tmp_path)
    reservation = reserve(repo)
    with repo._connect() as connection:
        root = repo._run_with_order(connection, "root")["run"]
        ledger, gate = root[FIELD], root[PREVIEW_GATE_FIELD]
        if damage == "schema":
            gate["schema_version"] = "unknown"
        elif damage == "extra_gate":
            gate["unexpected"] = True
        elif damage == "total":
            ledger["total_seconds"] = True
        elif damage == "missing_total":
            ledger.pop("total_seconds")
        elif damage == "charge":
            ledger["charged_seconds"] += 1
        elif damage == "seconds":
            ledger["active"]["reserved_seconds"] = 46
            reservation["reserved_seconds"] = 46
            ledger["charged_seconds"] = reservation["prior_charged_seconds"] + 46
        else:
            ledger["active"]["source_run_id"] = "../invalid"
            reservation["source_run_id"] = "../invalid"
        repo._upsert_run(connection, root)
    before = repo.get_run("root")
    with pytest.raises((ValueError, OrderConflictError)):
        if action == "settle":
            settle_preview_budget(repo, reservation, elapsed_seconds=1, outcome="failed")
        else:
            transition_preview_start(repo, reservation, start=action == "start")
    assert repo.get_run("root") == before
