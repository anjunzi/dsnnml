"""Preparation-source retry budget transactions; numerical proof explicitly mocked."""

import copy

import pytest

from dsnnml.service import tpe_delivery_recovery as recovery
from tests.service.test_tpe_multi_recovery_reservation import _next_generation


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("phase", ["failed", "interrupted"])
def test_preparation_source_retry_inherits_sealed_cumulative_budget(tmp_path, monkeypatch, stage, phase):
    repository, source, target = _next_generation(tmp_path, monkeypatch)
    run = repository.get_run(source)
    bill = run.pop("tpe_recovery_export_settlement")
    bill.update(stage=stage, phase=phase, settlement_performed=True)
    run["tpe_preparation_settlement"] = bill
    with repository._connect() as connection:
        repository._upsert_run(connection, run)
    before = copy.deepcopy(repository.get_run(source))
    clock = [0.]
    monkeypatch.setattr(recovery.time, "monotonic", lambda: clock[0])

    def proof(*args, **kwargs):
        clock[0] = 2.
        return {k: bill[k] for k in ("charged_seconds", "remaining_seconds", "reserved_epochs")}

    monkeypatch.setattr(recovery, "inspect_multi_delivery_recovery", proof)
    result = recovery.reserve_multi_delivery_recovery(repository, tmp_path, source, target)
    assert result["phase"] == "reserved" and not result["recovery_authorized"]
    assert result["charged_seconds"] == 37. and result["remaining_seconds"] == 83.
    assert result["reserved_epochs"] == 2 and repository.get_run(source) == before
