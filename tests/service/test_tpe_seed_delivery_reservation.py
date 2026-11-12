"""Actual completed CPU recovery bound to single-use delivery verification."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_seed_delivery_reservation import reserve_seeded_delivery
from dsnnml.service.tpe_seed_dispatch import execute_owned_seeded_retry
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from dsnnml.service.tpe_seed_settlement import DELIVERY_FIELD, SETTLEMENT_FIELD
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_authority import owned
from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker


@pytest.mark.skipif(os.name != "nt", reason="Actual owned completed CPU retry")
@pytest.mark.parametrize("mode", ["success", "failed", "authority_changed"])
def test_delivery_reservation_consumes_once_and_charges_verification(tmp_path, monkeypatch, mode):
    repository = owned(tmp_path, real=True, worker=_partial_seed_worker, max_reserved_epochs=12)
    reserve_seeded_retry(repository, tmp_path, "run", "child")
    prepare_seeded_retry(repository, tmp_path, "run", "child")
    execute_owned_seeded_retry(repository, tmp_path, "child")
    before = {name: _files(tmp_path / name) for name in ("run", "child")}
    source = repository.get_run_with_order("run")
    bill = repository.get_run("child")[SETTLEMENT_FIELD]
    _forbid_writes(monkeypatch)
    canceled = CancellationToken()
    canceled.request("cancel before delivery claim")
    with pytest.raises(CancellationRequested):
        reserve_seeded_delivery(repository, tmp_path, "child", cancellation_token=canceled)
    assert DELIVERY_FIELD not in repository.get_run("child")
    if mode != "success":
        def failing(*args, **kwargs):
            with pytest.raises(OrderConflictError):
                reserve_seeded_delivery(repository, tmp_path, "child")
            if mode == "authority_changed":
                changed = repository.get_run("child")
                changed["maintenance_note"] = "authority changed during verification"
                repository.upsert_run(changed)
            raise RuntimeError("injected selection failure")
        monkeypatch.setattr("dsnnml.service.tpe_seed_delivery_reservation.inspect_seeded_selection", failing)
        with pytest.raises(RuntimeError, match="injected selection failure") as error:
            reserve_seeded_delivery(repository, tmp_path, "child")
        result = repository.get_run("child")[DELIVERY_FIELD]
        if mode == "authority_changed":
            assert result["phase"] == "verifying" and error.value.seeded_delivery_settlement_error
        else:
            assert result["phase"] == "verification_failed"
    else:
        result = reserve_seeded_delivery(repository, tmp_path, "child")
        assert result["phase"] == "reserved"
        assert result["selection"]["delivery_seed"] == 7 and not result["selection"]["delivery_authorized"]
    if mode != "authority_changed":
        assert result["charged_seconds"] == bill["charged_seconds"] + result["verification_elapsed_seconds"]
        assert result["remaining_seconds"] == bill["remaining_seconds"] - result["verification_elapsed_seconds"]
        assert result["reserved_epochs"] == bill["reserved_epochs"] == 9
    assert not result["delivery_authorized"]
    with pytest.raises(OrderConflictError):
        reserve_seeded_delivery(repository, tmp_path, "child")
    assert repository.get_run("child")[DELIVERY_FIELD] == result
    assert repository.get_run("child")[SETTLEMENT_FIELD] == bill
    assert repository.get_run_with_order("run") == source
    assert {name: _files(tmp_path / name) for name in ("run", "child")} == before
