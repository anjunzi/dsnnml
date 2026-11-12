"""Real numerical reservation plus isolated SQLite transaction failure tests."""

import os
from concurrent.futures import ThreadPoolExecutor
from threading import Event

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_seed_authority import SEED_RETRY_FIELD
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_cnn_resume import _Interrupt
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker


@pytest.mark.skipif(os.name != "nt", reason="Actual owned partial CPU training")
def test_real_partial_seed_plan_reserved_once(tmp_path, monkeypatch):
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker)
    before = {k: _files(tmp_path / k) for k in ("run", "child")}
    source = repository.get_run_with_order("run")
    _forbid_writes(monkeypatch)
    result = reserve_seeded_retry(repository, tmp_path, "run", "child")
    assert result["phase"] == "reserved" and result["reserved_epochs"] == 3
    assert result["verification_elapsed_seconds"] > 0 and result["remaining_seconds"] > 0
    assert not result["recovery_authorized"]
    assert result == repository.get_run("child")[SEED_RETRY_FIELD]
    assert repository.get_run_with_order("run") == source
    assert {k: _files(tmp_path / k) for k in ("run", "child")} == before
    with pytest.raises(OrderConflictError):
        reserve_seeded_retry(repository, tmp_path, "run", "child")
    assert result == repository.get_run("child")[SEED_RETRY_FIELD]


def test_failed_numerical_verification_consumes_opportunity(tmp_path, monkeypatch):
    repository = owned(tmp_path)
    calls = []
    def fail(*args, **kwargs):
        calls.append(1)
        assert repository.get_run("child")[SEED_RETRY_FIELD]["phase"] == "verifying"
        raise ValueError("invalid source checkpoint")
    monkeypatch.setattr("dsnnml.service.tpe_seed_reservation.plan_seeded_retry", fail)
    with pytest.raises(ValueError, match="checkpoint"):
        reserve_seeded_retry(repository, tmp_path, "run", "child")
    saved = repository.get_run("child")[SEED_RETRY_FIELD]
    assert saved["phase"] == "verification_failed" and saved["verification_elapsed_seconds"] >= 0
    with pytest.raises(OrderConflictError):
        reserve_seeded_retry(repository, tmp_path, "run", "child")
    assert calls == [1] and repository.get_run("child")[SEED_RETRY_FIELD] == saved


def test_concurrent_request_cannot_repeat_claimed_verification(tmp_path, monkeypatch):
    repository = owned(tmp_path)
    entered, release = Event(), Event()
    def plan(*args, **kwargs):
        entered.set()
        assert release.wait(10)
        # Transaction-only fixture; real numerical plan is tested above.
        return {"authority": {"remaining_seconds": 120., "charged_seconds": .1},
                "cost": {"planned_reserved_epochs": 3}}
    monkeypatch.setattr("dsnnml.service.tpe_seed_reservation.plan_seeded_retry", plan)
    with ThreadPoolExecutor(max_workers=1) as pool:
        future = pool.submit(reserve_seeded_retry, repository, tmp_path, "run", "child")
        try:
            assert entered.wait(10)
            with pytest.raises(OrderConflictError):
                reserve_seeded_retry(repository, tmp_path, "run", "child")
        finally:
            release.set()
        result = future.result(timeout=10)
    assert result["phase"] == "reserved" and repository.get_run("child")[SEED_RETRY_FIELD] == result


def test_authority_change_prevents_settlement_and_keeps_consumed_claim(tmp_path, monkeypatch):
    repository = owned(tmp_path)
    def plan(*args, **kwargs):
        child = repository.get_run("child")
        child["status"] = "failed"
        repository.upsert_run(child)
        return {"authority": {"remaining_seconds": 120., "charged_seconds": .1},
                "cost": {"planned_reserved_epochs": 3}}
    monkeypatch.setattr("dsnnml.service.tpe_seed_reservation.plan_seeded_retry", plan)
    with pytest.raises(OrderConflictError):
        reserve_seeded_retry(repository, tmp_path, "run", "child")
    child = repository.get_run("child")
    assert child["status"] == "failed" and child[SEED_RETRY_FIELD]["phase"] == "verifying"


def test_cancel_before_claim_leaves_no_consumed_record(tmp_path):
    repository = owned(tmp_path)
    before = repository.get_run_with_order("child")
    with pytest.raises(CancellationRequested):
        reserve_seeded_retry(repository, tmp_path, "run", "child",
            cancellation_token=_Interrupt("seeded_retry_before_claim", 1))
    assert repository.get_run_with_order("child") == before
