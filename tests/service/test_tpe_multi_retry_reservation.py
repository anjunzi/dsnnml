"""Vector claim CAS and conservative verification accounting, not dispatch."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_retry_reservation as reservation
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from dsnnml.service.tpe_retry_reservation import FIELD, reserve_multi_tpe_retry, reserve_tpe_retry
from tests.service.test_tpe_multi_retry_registration import _source, _status
from tests.service.test_tpe_retry_registration import child


def prepared(tmp_path, monkeypatch):
    repo, _, source = _source(tmp_path)
    target = child(source, "reservation")
    repo.reserve_retry(source=source, initial_run=target)
    _status(repo, tmp_path / target["job_id"], target, "running")
    # Synthetic plan only exercises SQLite atomicity; real plans have CPU tests.
    monkeypatch.setattr("dsnnml.service.tpe_retry_reservation.plan_multi_tpe_retry", lambda *a, **k: {
        "version": "tpe-multi-retry-plan-v1",
        "authority": {"remaining_seconds": 100., "charged_seconds": 20.},
        "planned_reserved_epochs": 3})
    return repo, target


def test_vector_reservation_is_distinct_protected_and_single_use(tmp_path, monkeypatch):
    repo, target = prepared(tmp_path, monkeypatch)
    before = repo.get_run_with_order("run")
    with pytest.raises(ValueError):
        reserve_tpe_retry(repo, tmp_path, "run", target["job_id"])
    assert FIELD not in repo.get_run(target["job_id"])
    result = reserve_multi_tpe_retry(repo, tmp_path, "run", target["job_id"])
    assert result["version"] == "tpe-multi-retry-reservation-v1"
    assert result["plan"]["version"] == "tpe-multi-retry-plan-v1"
    assert result["phase"] == "reserved" and not result["recovery_authorized"]
    assert result["reserved_epochs"] == 3
    assert result["charged_seconds"] >= 20 and result["remaining_seconds"] <= 100
    for injection in ({}, {FIELD: None}, {FIELD: {"phase": "verifying"}}):
        repo.upsert_run({**repo.get_run(target["job_id"]), **injection})
        assert repo.get_run(target["job_id"])[FIELD] == result
    with pytest.raises(OrderConflictError):
        reserve_multi_tpe_retry(repo, tmp_path, "run", target["job_id"])
    assert repo.get_run_with_order("run") == before


def test_vector_claim_competing_connections(tmp_path, monkeypatch):
    repo, target = prepared(tmp_path, monkeypatch)

    def reserve():
        try:
            return reserve_multi_tpe_retry(ProductionOrderRepository(tmp_path), tmp_path, "run", target["job_id"])
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: reserve(), range(2)))
    assert sum(item is not None for item in results) == 1
    assert repo.get_run(target["job_id"])[FIELD]["phase"] == "reserved"


@pytest.mark.parametrize("fault", ["proof", "budget", "settlement", "authority"])
def test_vector_failed_claim_is_consumed_without_budget_refund(tmp_path, monkeypatch, fault):
    repo, target = prepared(tmp_path, monkeypatch)
    clock = [10.]
    monkeypatch.setattr("dsnnml.service.tpe_retry_reservation.time", SimpleNamespace(monotonic=lambda: clock[0]))
    planner = reservation.plan_multi_tpe_retry

    def plan(*args, **kwargs):
        clock[0] += 101 if fault == "budget" else .25
        if fault == "proof":
            raise ValueError("owned invalid evidence")
        if fault == "authority":
            repo.upsert_run({**repo.get_run("run"), "changed_during_proof": True})
        return planner(*args, **kwargs)

    monkeypatch.setattr("dsnnml.service.tpe_retry_reservation.plan_multi_tpe_retry", plan)
    if fault == "settlement":
        original = repo._upsert_run

        def fail(connection, run):
            original(connection, run)
            if run[FIELD]["phase"] != "verifying":
                raise OSError("owned settlement fault")
        monkeypatch.setattr(repo, "_upsert_run", fail)
    with pytest.raises((ValueError, OSError, TimeoutError)):
        reserve_multi_tpe_retry(repo, tmp_path, "run", target["job_id"])
    state = repo.get_run(target["job_id"])[FIELD]
    assert state["phase"] == ("verifying" if fault in {"authority", "settlement"} else "verification_failed")
    if state["phase"] == "verification_failed":
        assert state["verification_elapsed_seconds"] == (101 if fault == "budget" else .25)
    with pytest.raises(OrderConflictError):
        reserve_multi_tpe_retry(repo, tmp_path, "run", target["job_id"])


@pytest.mark.parametrize("point", ["tpe_before_retry_claim_commit", "tpe_before_retry_settlement_commit"])
def test_vector_cancellation_rolls_back_only_its_transaction(tmp_path, monkeypatch, point):
    repo, target = prepared(tmp_path, monkeypatch)

    class Cancel(CancellationToken):
        def raise_if_requested(self, phase=None):
            if phase == point:
                raise CancellationRequested("owned cancellation", phase)
            return super().raise_if_requested(phase)

    with pytest.raises(CancellationRequested):
        reserve_multi_tpe_retry(repo, tmp_path, "run", target["job_id"], cancellation_token=Cancel())
    run = repo.get_run(target["job_id"])
    if point == "tpe_before_retry_claim_commit":
        assert FIELD not in run
    else:
        assert run[FIELD]["phase"] == "verifying"
