"""Temporary transactional fences; fixture settlement is not OS stop evidence."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from dsnnml.service.cnn_control_budget import FIELD as BUDGET
from dsnnml.service.cnn_control_dispatch_gate import (
    FIELD,
    close_unreserved,
    is_closed_unreserved,
    pending_gate,
)
from dsnnml.service.order_repository import OrderConflictError
from tests.service.test_cnn_control_remaining_budget import remaining, source


def prepared(tmp_path):
    repo, plan = source(tmp_path)
    run = repo.get_run("retry-a")
    claim = {"attempt_run_id": "retry-a", "source_run_id": "root", "root_run_id": "root"}
    run.update(status="running", cnn_control_recovery=claim)
    run[FIELD] = pending_gate(claim)
    with repo._connect() as connection:
        repo._upsert_run(connection, run)  # synthetic registered identity, no launch
    return repo, plan, run


def test_closed_unused_permission_fences_late_budget_reservation(tmp_path):
    repo, plan, run = prepared(tmp_path)
    before = repo.get_run("root")[BUDGET]
    closed = close_unreserved(repo, "retry-a", reason="prelaunch_failed")
    assert closed[FIELD]["state"] == "closed_unreserved"
    with pytest.raises(OrderConflictError, match="gate is not pending"):
        remaining(repo, plan)
    assert repo.get_run("root")[BUDGET] == before
    repo.upsert_run({**run, "status": "failed", FIELD: pending_gate(run["cnn_control_recovery"])})
    final = repo.get_run("retry-a")
    assert final[FIELD] == closed[FIELD]
    assert is_closed_unreserved(final, repo.get_run_with_order("root"))
    assert close_unreserved(repo, "retry-a", reason="queue_rejected") is None


def test_reserved_or_stale_permission_cannot_be_closed_or_refunded(tmp_path):
    repo, plan, run = prepared(tmp_path)
    reservation = remaining(repo, plan)
    assert reservation["reserved_ms"] == 749
    before = repo.get_run("root")[BUDGET]
    assert repo.get_run("retry-a")[FIELD]["state"] == "budget_reserved"
    assert close_unreserved(repo, "retry-a", reason="service_restart", observed=run) is None
    assert close_unreserved(repo, "retry-a", reason="prelaunch_failed") is None
    repo.upsert_run({**repo.get_run("retry-a"), "status": "failed"})
    assert not is_closed_unreserved(repo.get_run("retry-a"), repo.get_run_with_order("root"))
    assert repo.get_run("root")[BUDGET] == before


def test_close_and_start_are_mutually_exclusive(tmp_path):
    repo, plan, _ = prepared(tmp_path)
    before = repo.get_run("root")[BUDGET]
    barrier = Barrier(2)
    def act(start):
        barrier.wait(timeout=10)
        if not start:
            return close_unreserved(repo, "retry-a", reason="canceled")
        try:
            return remaining(repo, plan)
        except OrderConflictError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(act, [False, True]))
    assert sum(result is not None for result in results) == 1
    state = repo.get_run("retry-a")[FIELD]["state"]
    if state == "closed_unreserved":
        assert repo.get_run("root")[BUDGET] == before
    else:
        assert state == "budget_reserved" and repo.get_run("root")[BUDGET]["active"] == "retry-a"


@pytest.mark.parametrize("reserved", [False, True])
def test_manager_restart_closes_only_unused_permission(tmp_path, reserved):
    from dsnnml.service.job_manager import JobManager

    repo, plan, _ = prepared(tmp_path)
    if reserved:
        remaining(repo, plan)
    before = repo.get_run("root")[BUDGET]
    manager = JobManager(repo.jobs_dir)
    try:
        run = repo.get_run("retry-a")
        assert run["status"] == "failed"
        assert run[FIELD]["state"] == ("budget_reserved" if reserved else "closed_unreserved")
        assert is_closed_unreserved(run, repo.get_run_with_order("root")) is not reserved
        assert repo.get_run("root")[BUDGET] == before
        if not reserved:
            repo.upsert_run({**run, "status": "running"})  # late in-memory worker cannot reopen gate
            with pytest.raises(OrderConflictError, match="gate is not pending"):
                remaining(repo, plan)
            assert repo.get_run("root")[BUDGET] == before
    finally:
        manager.shutdown(wait=True)
