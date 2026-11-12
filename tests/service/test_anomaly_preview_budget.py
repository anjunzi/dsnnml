"""Temporary SQLite budget transactions; no model or subprocess execution."""

from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace

import pytest

from dsnnml.service.anomaly_preview_budget import (
    FIELD,
    budgeted_anomaly_preview,
    reserve_preview_budget,
    settle_preview_budget,
)
from dsnnml.service.anomaly_preview_process import PreviewOwnershipUnknown
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from tests.service.test_anomaly_search_authority import prepared


def setup(tmp_path):
    _, records = prepared(tmp_path)
    repo = ProductionOrderRepository(tmp_path)
    repo.reserve(order=records["root"]["order"], job_id="root", request_fingerprint="fixture", idempotency_key=None)
    repo.upsert_run(records["root"]["run"])
    return repo


def reserve(repo, operation="operation", seconds=10, charge=5):
    return reserve_preview_budget(repo, [repo.get_run_with_order("root")], "root", operation,
                                  supervised_charge=charge, seconds=seconds)


@pytest.mark.parametrize("outcome", ["succeeded", "failed"])
def test_outcome_charged_and_old_status_writer_cannot_erase_ledger(tmp_path, outcome):
    repo = setup(tmp_path)
    stale = repo.get_run("root")
    reservation = reserve(repo)
    assert repo.get_run("root")[FIELD]["charged_seconds"] == 15
    repo.upsert_run(stale)
    assert repo.get_run("root")[FIELD]["active"]["operation_id"] == "operation"
    settled = settle_preview_budget(repo, reservation, elapsed_seconds=2, outcome=outcome)
    assert settled["charged_seconds"] == 7 and settled["active"] is None
    with pytest.raises(OrderConflictError):
        settle_preview_budget(repo, reservation, elapsed_seconds=0, outcome=outcome)
    second = reserve(repo, operation="second", charge=5)
    assert second["prior_charged_seconds"] == 7


def test_unsettled_owner_remains_fenced_after_repository_reopen(tmp_path):
    repo = setup(tmp_path)
    reserve(repo)
    reopened = ProductionOrderRepository(tmp_path)
    with pytest.raises(OrderConflictError, match="active owner"):
        reserve(reopened, operation="another")
    assert reopened.get_run("root")[FIELD]["charged_seconds"] == 15


def test_two_simultaneous_claims_have_one_winner(tmp_path):
    repo = setup(tmp_path)
    observation = [repo.get_run_with_order("root")]
    def claim(identifier):
        try:
            return reserve_preview_budget(repo, observation, "root", identifier, supervised_charge=5, seconds=10)
        except OrderConflictError:
            return None
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(claim, ["first", "second"]))
    assert sum(item is not None for item in results) == 1


def test_overshoot_is_not_hidden_and_exhausted_budget_rejects(tmp_path):
    repo = setup(tmp_path)
    reservation = reserve(repo)
    result = settle_preview_budget(repo, reservation, elapsed_seconds=28, outcome="failed")
    assert result["charged_seconds"] == 33
    with pytest.raises(TimeoutError):
        reserve(repo, operation="again", seconds=1)


@pytest.mark.parametrize("elapsed", [-1, True, float("inf"), 10 ** 1000])
def test_invalid_settlement_does_not_release_owner(tmp_path, elapsed):
    repo = setup(tmp_path)
    reservation = reserve(repo)
    with pytest.raises(ValueError):
        settle_preview_budget(repo, reservation, elapsed_seconds=elapsed, outcome="failed")
    assert repo.get_run("root")[FIELD]["active"] is not None


@pytest.mark.parametrize("error_type", [ValueError, TimeoutError])
def test_failed_isolated_preview_is_persistently_charged(tmp_path, monkeypatch, error_type):
    from dsnnml.service import anomaly_search_authority as authority
    from dsnnml.service import anomaly_search_isolated_preview as isolated
    repo = setup(tmp_path)
    def observe(*args, **kwargs):
        return dict(records=[repo.get_run_with_order("root")],
            contexts={"root": SimpleNamespace(parameters={"hpo": {"timeout_seconds": 30}})},
            sources={"root": {"charged_elapsed_seconds": 5}}, recheck=lambda: None)
    monkeypatch.setattr(authority, "inspect_anomaly_stopped_sources", observe)
    def fail(*args, **kwargs):
        reservation = kwargs["_reservation"]
        assert repo.get_run("root")[FIELD]["active"]["operation_id"] == reservation["operation_id"]
        raise error_type("injected isolated failure")
    monkeypatch.setattr(isolated, "isolated_anomaly_preview", fail)
    for _ in range(2):
        previous = repo.get_run("root").get(FIELD, {}).get("charged_seconds", 5)
        with pytest.raises(error_type, match="injected"):
            budgeted_anomaly_preview(repo, tmp_path, "root")
        ledger = repo.get_run("root")[FIELD]
        assert ledger["active"] is None and ledger["last"]["outcome"] == "failed"
        assert ledger["charged_seconds"] > previous


@pytest.mark.parametrize("error_type", [SystemExit, KeyboardInterrupt, PreviewOwnershipUnknown])
def test_interrupted_preview_keeps_persistent_owner(tmp_path, monkeypatch, error_type):
    from dsnnml.service import anomaly_search_authority as authority
    from dsnnml.service import anomaly_search_isolated_preview as isolated
    repo = setup(tmp_path)
    def observe(*args, **kwargs):
        return dict(records=[repo.get_run_with_order("root")],
            contexts={"root": SimpleNamespace(parameters={"hpo": {"timeout_seconds": 30}})},
            sources={"root": {"charged_elapsed_seconds": 5}}, recheck=lambda: None)
    monkeypatch.setattr(authority, "inspect_anomaly_stopped_sources", observe)
    reserved = {}
    def interrupt(*args, **kwargs):
        reserved.update(repo.get_run("root")[FIELD])
        raise error_type("interrupted preview ownership unknown")
    monkeypatch.setattr(isolated, "isolated_anomaly_preview", interrupt)
    with pytest.raises(error_type, match="ownership unknown"):
        budgeted_anomaly_preview(repo, tmp_path, "root")
    assert repo.get_run("root")[FIELD] == reserved
    assert reserved["active"] is not None and reserved["last"] is None
    reopened = ProductionOrderRepository(tmp_path)
    with pytest.raises((OrderConflictError, TimeoutError)):
        budgeted_anomaly_preview(reopened, tmp_path, "root")
