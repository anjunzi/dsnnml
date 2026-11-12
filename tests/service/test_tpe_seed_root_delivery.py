"""Root reservations consume once and never overwrite concurrent authority."""

import copy
import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_seed_root_delivery as delivery
from dsnnml.service.order_repository import (
    AuthorityChangedError,
    OrderConflictError,
    ReadOnlyRunRepository,
)
from dsnnml.service.tpe_seed_root_execution import execute_owned_seeded_root
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_root_execution import registered_root


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU root reservation")
@pytest.mark.parametrize("mode", ["success", "cancel", "corrupt", "race"])
def test_root_reservation_is_single_use_with_accounting(tmp_path, monkeypatch, mode):
    repository = registered_root(tmp_path)
    execute_owned_seeded_root(repository, tmp_path, "run")
    before = repository.get_run_with_order("run")
    root = tmp_path / "run"
    token = CancellationToken()
    _forbid_writes(monkeypatch)
    upsert = repository._upsert_run
    if mode == "cancel":
        def cancel_commit(connection, value):
            upsert(connection, value)
            if value.get(delivery.ROOT_DELIVERY_FIELD, {}).get("phase") == "reserved":
                token.request("cancel root reservation before commit")
        monkeypatch.setattr(repository, "_upsert_run", cancel_commit)
    if mode == "corrupt":
        path = next(root.glob("tpe/candidate-*/seed-*/trial-*/checkpoints/in_progress/*.pt"))
        path.write_bytes(path.read_bytes() + b"corrupt root checkpoint")
    if mode == "race":
        inspect = delivery.inspect_seeded_root_result

        def changed(*args, **kwargs):
            result = inspect(*args, **kwargs)
            with repository._connect() as connection:
                upsert(connection, {**repository.get_run("run"), "maintenance_note": "concurrent root owner"})
            return result
        monkeypatch.setattr(delivery, "inspect_seeded_root_result", changed)
    files = _files(root)
    if mode == "success":
        value = delivery.reserve_seeded_root_delivery(repository, tmp_path, "run")
        assert value["phase"] == "reserved" and value["reserved_epochs"] == 8
        assert value["epoch_accounting_confirmed"] and value["settlement_performed"]
        assert value["source"]["selection"]["delivery_seed"] == 7
        assert not value["delivery_authorized"]
    else:
        error_type = {"cancel": CancellationRequested, "corrupt": ValueError, "race": AuthorityChangedError}[mode]
        with pytest.raises(error_type) as failure:
            delivery.reserve_seeded_root_delivery(repository, tmp_path, "run", cancellation_token=token)
        value = repository.get_run("run")[delivery.ROOT_DELIVERY_FIELD]
        if mode == "race":
            assert value["phase"] == "verifying"
            assert failure.value.seeded_root_delivery_settlement_error
            assert repository.get_run("run")["maintenance_note"] == "concurrent root owner"
        else:
            assert value == failure.value.seeded_root_delivery
            assert value["phase"] == ("verification_canceled" if mode == "cancel" else "verification_failed")
            assert value["reserved_epochs"] is None and not value["epoch_accounting_confirmed"]
    if mode != "race":
        limit = before["order"]["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"]
        assert value["verification_elapsed_seconds"] > 0
        assert value["charged_seconds"] == value["stopped"]["elapsed_seconds_upper_bound"] + value["verification_elapsed_seconds"]
        assert value["remaining_seconds"] == pytest.approx(max(0., limit - value["charged_seconds"]))
        assert repository.get_run("run") == {**before["run"], delivery.ROOT_DELIVERY_FIELD: value}
    assert repository.get_run("run")["status"] == "running"
    current = repository.get_run_with_order("run")
    with pytest.raises(OrderConflictError, match="consumed"):
        delivery.reserve_seeded_root_delivery(repository, tmp_path, "run")
    assert repository.get_run_with_order("run") == current and _files(root) == files
    reader = ReadOnlyRunRepository(repository.db_path)
    if mode != "success":
        with pytest.raises(ValueError):
            delivery.load_seeded_root_reservation(reader, tmp_path, "run")
    else:
        assert delivery.load_seeded_root_reservation(reader, tmp_path, "run") == value
        detached = delivery.load_seeded_root_reservation(reader, tmp_path, "run")
        detached["source"]["selection"]["delivery_seed"] = 99
        assert repository.get_run_with_order("run") == current
        canceled = CancellationToken()
        canceled.request("cancel reservation inspection")
        with pytest.raises(CancellationRequested):
            delivery.load_seeded_root_reservation(reader, tmp_path, "run", cancellation_token=canceled)
        for change in ({"remaining_seconds": value["remaining_seconds"] + 1}, {"extra": True},
                       {"reserved_epochs": True}, {"verification_elapsed_seconds": True}):
            changed = {**current["run"], delivery.ROOT_DELIVERY_FIELD: {**copy.deepcopy(value), **change}}
            with repository._connect() as connection:
                upsert(connection, changed)
            with pytest.raises(ValueError):
                delivery.load_seeded_root_reservation(reader, tmp_path, "run")
            assert repository.get_run("run") == changed and _files(root) == files
        with repository._connect() as connection:
            upsert(connection, current["run"])  # Restore controlled private fixture corruption.
        path = next(root.glob("tpe/candidate-*/seed-*/trial-*/checkpoints/in_progress/*.pt"))
        path.write_bytes(path.read_bytes() + b"changed after root reservation")
        corrupted = _files(root)
        with pytest.raises(ValueError):
            delivery.load_seeded_root_reservation(reader, tmp_path, "run")
        assert _files(root) == corrupted
    assert repository.get_run_with_order("run") == current
