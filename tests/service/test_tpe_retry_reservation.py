"""SQLite claim/settlement isolation; numerical evidence has separate CPU tests."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from dsnnml.service.tpe_retry_reservation import FIELD, reserve_tpe_retry
from tests.service.test_tpe_retry_registration import child, root


def prepared(tmp_path, monkeypatch):
    repository = ProductionOrderRepository(tmp_path)
    source = root(repository)
    target = child(source, "budget")
    repository.reserve_retry(source=source, initial_run=target)
    target["status"] = "running"
    repository.upsert_run(target)
    # Only transaction mechanics are under test here; never a production plan.
    monkeypatch.setattr("dsnnml.service.tpe_retry_reservation.plan_tpe_retry", lambda *a, **k: {
        "authority": {"remaining_seconds": 100., "charged_seconds": 20.},
        "planned_reserved_epochs": 3})
    return repository, target


def test_status_writers_cannot_introduce_replace_or_erase_reservation(tmp_path, monkeypatch):
    repository, target = prepared(tmp_path, monkeypatch)
    repository.upsert_run({**target, FIELD: {"phase": "reserved"}})
    assert FIELD not in repository.get_run(target["job_id"])
    result = reserve_tpe_retry(repository, tmp_path, "root", target["job_id"])
    assert result["phase"] == "reserved" and not result["recovery_authorized"]
    for injected in ({}, {FIELD: None}, {FIELD: {"phase": "verifying"}}):
        repository.upsert_run({**target, **injected})
        assert repository.get_run(target["job_id"])[FIELD] == result
    with pytest.raises(OrderConflictError):
        reserve_tpe_retry(repository, tmp_path, "root", target["job_id"])


def test_two_connections_only_one_verification_claim(tmp_path, monkeypatch):
    repository, target = prepared(tmp_path, monkeypatch)

    def reserve():
        try:
            return reserve_tpe_retry(ProductionOrderRepository(tmp_path), tmp_path, "root", target["job_id"])
        except ValueError:
            return None

    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: reserve(), range(2)))
    assert sum(result is not None for result in results) == 1
    assert repository.get_run(target["job_id"])[FIELD]["phase"] == "reserved"


@pytest.mark.parametrize("elapsed", [0., .25])
def test_verification_failure_is_charged_and_not_reissued(tmp_path, monkeypatch, elapsed):
    repository, target = prepared(tmp_path, monkeypatch)
    clock = [10.]
    monkeypatch.setattr("dsnnml.service.tpe_retry_reservation.time", SimpleNamespace(monotonic=lambda: clock[0]))

    def fail(*args, **kwargs):
        clock[0] += elapsed
        raise ValueError("invalid numerical checkpoint")

    monkeypatch.setattr("dsnnml.service.tpe_retry_reservation.plan_tpe_retry", fail)
    with pytest.raises(ValueError, match="numerical"):
        reserve_tpe_retry(repository, tmp_path, "root", target["job_id"])
    state = repository.get_run(target["job_id"])[FIELD]
    assert state["phase"] == "verification_failed" and state["verification_elapsed_seconds"] == elapsed
    with pytest.raises(OrderConflictError):
        reserve_tpe_retry(repository, tmp_path, "root", target["job_id"])


def test_failed_settlement_rolls_back_and_keeps_consumed_claim(tmp_path, monkeypatch):
    repository, target = prepared(tmp_path, monkeypatch)
    original = repository._upsert_run

    def fail_settlement(connection, info):
        original(connection, info)
        if info[FIELD]["phase"] != "verifying":
            raise OSError("injected settlement failure")

    monkeypatch.setattr(repository, "_upsert_run", fail_settlement)
    with pytest.raises(OSError) as error:
        reserve_tpe_retry(repository, tmp_path, "root", target["job_id"])
    assert "settlement" in error.value.tpe_reservation_settlement_error
    assert repository.get_run(target["job_id"])[FIELD]["phase"] == "verifying"
    with pytest.raises(OrderConflictError):
        reserve_tpe_retry(repository, tmp_path, "root", target["job_id"])


@pytest.mark.parametrize("changed", [None, "root", "parent", "child"])
@pytest.mark.parametrize("failed", [False, True])
def test_third_generation_reservation_checks_all_ancestors(tmp_path, monkeypatch, changed, failed):
    repository, parent = prepared(tmp_path, monkeypatch)
    repository.upsert_run({**parent, "status": "failed"})
    source = repository.get_run_with_order(parent["job_id"])
    target = child(source, "third-budget")
    repository.reserve_retry(source=source, initial_run=target)
    repository.upsert_run({**target, "status": "running"})
    before = [repository.get_run("root"), repository.get_run(parent["job_id"])]

    def plan(*args, **kwargs):
        if changed:
            identifier = {"root": "root", "parent": parent["job_id"], "child": target["job_id"]}[changed]
            repository.upsert_run({**repository.get_run(identifier), "changed_during_proof": True})
        if failed:
            raise ValueError("owned numerical failure")
        return {"authority": {"charged_seconds": 20., "remaining_seconds": 100.}, "planned_reserved_epochs": 4}

    monkeypatch.setattr("dsnnml.service.tpe_retry_reservation.plan_tpe_retry", plan)
    if changed or failed:
        with pytest.raises(ValueError):
            reserve_tpe_retry(repository, tmp_path, parent["job_id"], target["job_id"])
    else:
        assert reserve_tpe_retry(repository, tmp_path, parent["job_id"], target["job_id"])["reserved_epochs"] == 4
    expected = "verifying" if changed else "verification_failed" if failed else "reserved"
    assert repository.get_run(target["job_id"])[FIELD]["phase"] == expected
    if not changed:
        assert [repository.get_run("root"), repository.get_run(parent["job_id"])] == before


@pytest.mark.parametrize("point", ["tpe_before_retry_claim_commit", "tpe_before_retry_settlement_commit"])
def test_reservation_cancellation_inside_sql_rolls_back(tmp_path, monkeypatch, point):
    repository, target = prepared(tmp_path, monkeypatch)

    class Cancel(CancellationToken):
        def raise_if_requested(self, phase=None):
            if phase == point:
                raise CancellationRequested("owned SQL cancellation", phase)
            return super().raise_if_requested(phase)

    with pytest.raises(CancellationRequested):
        reserve_tpe_retry(repository, tmp_path, "root", target["job_id"], cancellation_token=Cancel())
    result = repository.get_run(target["job_id"])
    if point == "tpe_before_retry_claim_commit":
        assert FIELD not in result
    else:
        assert result[FIELD]["phase"] == "verifying"
