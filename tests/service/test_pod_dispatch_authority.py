"""Atomic invocation-vs-close checks, using actual SQLite and local owner identity."""

from concurrent.futures import ThreadPoolExecutor
from threading import Barrier

import pytest

from dsnnml.service import pod_dispatch_authority as dispatch
from dsnnml.service import pod_launch_authority as launch
from dsnnml.service.order_repository import ProductionOrderRepository


@pytest.fixture
def pending(tmp_path):
    repo = ProductionOrderRepository(tmp_path)
    order = {"order_id": "order-one", "recipe_snapshot": {"nodes": [{"component": "PODProjection"}]}}
    run = {"job_id": "run-one", "order_id": "order-one", "status": "pending", "execution_mode": "thread"}
    repo.reserve(order=order, job_id=run["job_id"], request_fingerprint="fixture", idempotency_key="once", initial_run=run)
    workspace = tmp_path / run["job_id"]
    workspace.mkdir()
    return repo, order, run, workspace


def test_registration_and_stale_writes_preserve_gate(pending):
    repo, _, run, _ = pending
    gate = repo.get_run(run["job_id"])[dispatch.FIELD]
    assert gate["state"] == "pending"
    repo.upsert_run({**run, dispatch.FIELD: {"state": "forged"}})
    assert repo.get_run(run["job_id"])[dispatch.FIELD] == gate


@pytest.mark.parametrize("entered", [False, True])
def test_closed_permission_cannot_be_acquired_or_reopened(pending, entered):
    repo, order, run, workspace = pending
    if entered:
        dispatch.enter_worker(repo, run["job_id"], start=True, started_at="test")
    closed = dispatch.close_unlaunched(repo, run["job_id"], reason="service_restart")
    assert closed[dispatch.FIELD]["state"] == "closed_unlaunched"
    assert dispatch.enter_worker(repo, run["job_id"], start=True, started_at="late") is None
    repo.upsert_run({**run, "status": "running"})
    with pytest.raises(ValueError, match="permission"):
        launch.begin(repo, run["job_id"], order, workspace, "thread")
    assert dispatch.is_closed_unlaunched(repo.get_run_with_order(run["job_id"]), repo.jobs_dir)
    assert launch.FIELD not in repo.get_run(run["job_id"])


def test_used_invocation_cannot_be_closed_as_unlaunched(pending):
    repo, order, run, workspace = pending
    dispatch.enter_worker(repo, run["job_id"], start=True, started_at="test")
    launch.begin(repo, run["job_id"], order, workspace, "thread")
    before = repo.get_run(run["job_id"])
    assert dispatch.close_unlaunched(repo, run["job_id"], reason="queue_rejected") is None
    assert not dispatch.is_closed_unlaunched(repo.get_run_with_order(run["job_id"]), repo.jobs_dir)
    assert repo.get_run(run["job_id"]) == before


@pytest.mark.parametrize("attempt", range(4))
def test_invocation_and_closure_compete_in_one_transaction(pending, attempt):
    repo, order, run, workspace = pending
    dispatch.enter_worker(repo, run["job_id"], start=True, started_at="test")
    barrier = Barrier(2)
    def begin():
        barrier.wait(timeout=5)
        try:
            launch.begin(repo, run["job_id"], order, workspace, "thread")
            return True
        except ValueError:
            return False
    def close():
        barrier.wait(timeout=5)
        return dispatch.close_unlaunched(repo, run["job_id"], reason="service_restart") is not None
    with ThreadPoolExecutor(max_workers=2) as pool:
        a, b = pool.submit(begin), pool.submit(close)
        invoked, closed = a.result(timeout=10), b.result(timeout=10)
    assert invoked is not closed
    result = repo.get_run(run["job_id"])
    assert (launch.FIELD in result) is invoked
    assert result[dispatch.FIELD]["state"] == ("invoking" if invoked else "closed_unlaunched")


@pytest.mark.parametrize("fault", ["scope", "binding", "missing"])
def test_unknown_dispatch_cannot_manufacture_closed_proof(pending, monkeypatch, fault):
    repo, _, run, _ = pending
    if fault == "scope":
        monkeypatch.setattr(dispatch, "observe_pod_process", lambda *a, **k: {"status": "unknown"})
    else:
        with repo._connect() as connection:
            current = repo._run_with_order(connection, run["job_id"])["run"]
            if fault == "missing":
                current.pop(dispatch.FIELD)
            else:
                current[dispatch.FIELD]["binding_sha256"] = "0" * 64
            repo._upsert_run(connection, current)
    before = repo.get_run(run["job_id"])
    if fault == "missing":
        assert dispatch.close_unlaunched(repo, run["job_id"], reason="service_restart") is None
    else:
        with pytest.raises(ValueError):
            dispatch.close_unlaunched(repo, run["job_id"], reason="service_restart")
    assert repo.get_run(run["job_id"]) == before
