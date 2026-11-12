"""Temporary SQLite delivery gate tests, not numerical/worker evidence."""

from concurrent.futures import ThreadPoolExecutor

import pytest

from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_delivery_reservation import FIELD, reserve_tpe_delivery
from tests.service.test_tpe_retry_registration import root


def setup(tmp_path, monkeypatch):
    repository = ProductionOrderRepository(tmp_path)
    source = root(repository)
    repository.upsert_run({**source["run"], "status": "running"})
    spec = {"context": None, "spec": {}, "timeout_seconds": 120, "max_reserved_epochs": 256}
    evidence = {"charged_seconds": 10., "remaining_seconds": 110., "reserved_epochs": 2,
                "journal_sha256": "test-only-pin"}
    monkeypatch.setattr("dsnnml.service.tpe_delivery_reservation._delivery_source",
                        lambda *a: (spec, dict(evidence)))
    monkeypatch.setattr("dsnnml.service.tpe_delivery_reservation.inspect_tpe_selection",
                        lambda *a, **k: {"selected_trial": 1})
    return repository


def test_two_connections_only_one_delivery_verification(tmp_path, monkeypatch):
    repository = setup(tmp_path, monkeypatch)
    checks = []
    def inspect(*args, **kwargs):
        checks.append(True)
        return {"selected_trial": 1}
    monkeypatch.setattr("dsnnml.service.tpe_delivery_reservation.inspect_tpe_selection", inspect)
    def reserve(_):
        try:
            return reserve_tpe_delivery(ProductionOrderRepository(tmp_path), tmp_path, "root")
        except ValueError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(reserve, range(2)))
    assert len(checks) == 1 and sum(value is not None for value in results) == 1
    assert repository.get_run("root")[FIELD]["phase"] == "reserved"


def test_selection_failure_is_consumed(tmp_path, monkeypatch):
    repository = setup(tmp_path, monkeypatch)
    def fail(*args, **kwargs):
        raise ValueError("invalid completed tensors")
    monkeypatch.setattr("dsnnml.service.tpe_delivery_reservation.inspect_tpe_selection", fail)
    with pytest.raises(ValueError, match="tensors"):
        reserve_tpe_delivery(repository, tmp_path, "root")
    assert repository.get_run("root")[FIELD]["phase"] == "verification_failed"
    with pytest.raises(ValueError, match="already consumed"):
        reserve_tpe_delivery(repository, tmp_path, "root")


@pytest.mark.parametrize("interrupted,uncommitted", [(True, True), (1, False), (False, 1), ("true", False)])
def test_export_settlement_modes_are_explicit_and_exclusive(interrupted, uncommitted):
    from dsnnml.service.tpe_export_supervision import settle_export_supervision

    with pytest.raises(ValueError, match="mutually exclusive booleans"):
        settle_export_supervision(None, None, None, interrupted=interrupted, uncommitted=uncommitted)


def test_settlement_write_failure_keeps_claim_and_rolls_back(tmp_path, monkeypatch):
    repository = setup(tmp_path, monkeypatch)
    original = repository._upsert_run
    def fail(connection, info):
        original(connection, info)
        if info[FIELD]["phase"] != "verifying":
            raise OSError("delivery settlement failure")
    monkeypatch.setattr(repository, "_upsert_run", fail)
    with pytest.raises(OSError) as error:
        reserve_tpe_delivery(repository, tmp_path, "root")
    assert "settlement failure" in error.value.tpe_delivery_settlement_error
    assert repository.get_run("root")[FIELD]["phase"] == "verifying"
    with pytest.raises(ValueError, match="already consumed"):
        reserve_tpe_delivery(repository, tmp_path, "root")


@pytest.mark.parametrize("changed", [None, "root", "parent", "child"])
@pytest.mark.parametrize("failed", [False, True])
def test_delivery_reservation_checks_complete_retry_ancestry(tmp_path, monkeypatch, changed, failed):
    from tests.service.test_tpe_retry_registration import child

    repository = setup(tmp_path, monkeypatch)
    repository.upsert_run({**repository.get_run("root"), "status": "failed"})
    parent = child(repository.get_run_with_order("root"), "parent")
    repository.reserve_retry(source=repository.get_run_with_order("root"), initial_run=parent)
    repository.upsert_run({**parent, "status": "failed"})
    source = repository.get_run_with_order(parent["job_id"])
    target = child(source, "child")
    repository.reserve_retry(source=source, initial_run=target)
    repository.upsert_run({**target, "status": "running"})
    before = [repository.get_run("root"), repository.get_run(parent["job_id"])]

    def selection(*args, **kwargs):
        if changed:
            identifier = {"root": "root", "parent": parent["job_id"], "child": target["job_id"]}[changed]
            repository.upsert_run({**repository.get_run(identifier), "changed_during_selection": True})
        if failed:
            raise ValueError("owned selection failure")
        return {"selected_trial": 1}

    monkeypatch.setattr("dsnnml.service.tpe_delivery_reservation.inspect_tpe_selection", selection)
    if changed or failed:
        with pytest.raises(ValueError):
            reserve_tpe_delivery(repository, tmp_path, target["job_id"])
    else:
        assert reserve_tpe_delivery(repository, tmp_path, target["job_id"])["phase"] == "reserved"
    expected = "verifying" if changed else "verification_failed" if failed else "reserved"
    assert repository.get_run(target["job_id"])[FIELD]["phase"] == expected
    if not changed:
        assert [repository.get_run("root"), repository.get_run(parent["job_id"])] == before


@pytest.mark.parametrize("point", ["tpe_before_delivery_claim_commit", "tpe_before_delivery_settlement_commit"])
def test_delivery_cancellation_after_sql_write_rolls_back(tmp_path, monkeypatch, point):
    from dsnnml.domain.cancellation import CancellationRequested, CancellationToken

    repository = setup(tmp_path, monkeypatch)

    class Cancel(CancellationToken):
        def raise_if_requested(self, phase=None):
            if phase == point:
                raise CancellationRequested("owned delivery SQL cancellation", phase)
            return super().raise_if_requested(phase)

    with pytest.raises(CancellationRequested):
        reserve_tpe_delivery(repository, tmp_path, "root", cancellation_token=Cancel())
    run = repository.get_run("root")
    if point == "tpe_before_delivery_claim_commit":
        assert FIELD not in run
    else:
        assert run[FIELD]["phase"] == "verifying"
