"""Pending reconciliation proof and explicit unknown owner; no fake recovery."""

import copy

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_seed_root_settlement_reconciliation as reconciliation
from dsnnml.service.tpe_seed_completion import _digest
from dsnnml.service.tpe_seed_root_finalization_settlement import ROOT_FINALIZATION_SETTLEMENT_FIELD
from tests.service.test_tpe_seed_root_pending_settlement import Reader


@pytest.mark.parametrize("mode", ["pending", "preclaim", "extra", "hash", "run", "race", "recursive", "cancel"])
def test_pending_reconciliation_does_not_infer_owner_death(tmp_path, monkeypatch, mode):
    repository = Reader()
    before = copy.deepcopy(repository.record["run"])
    if mode == "preclaim":
        before.pop(ROOT_FINALIZATION_SETTLEMENT_FIELD)
    if mode == "recursive":
        before[ROOT_FINALIZATION_SETTLEMENT_FIELD]["phase"] = "reconciling"
    observed = {"proved_previous_settlement_stop": True}
    claim = reconciliation._claim("run", before, _digest(observed))
    if mode == "extra":
        claim["owner_dead"] = True
    if mode == "hash":
        claim["observation_sha256"] = "0" * 64
    repository.record["run"] = {**before, ROOT_FINALIZATION_SETTLEMENT_FIELD: claim}
    if mode == "run":
        repository.record["run"]["status"] = "failed"
    original = copy.deepcopy(repository.record)
    calls = []

    def inspect(reader, jobs_root, run_id, token):
        calls.append(reader.get_run_with_order(run_id))
        if mode == "race":
            repository.record["run"]["maintenance_note"] = "concurrent"
        return observed

    monkeypatch.setattr(reconciliation, "_inspect_source", inspect)
    token = CancellationToken()
    if mode == "cancel":
        token.request("already canceled")
    if mode in {"pending", "preclaim"}:
        result = reconciliation.inspect_pending_root_reconciliation(repository, tmp_path, "run", cancellation_token=token)
        assert result["owner_liveness"] == "unproven" and result["reconciliation_elapsed_seconds"] is None
        assert not result["recovery_authorized"] and not result["settlement_performed"]
        assert not result["run_success_authorized"]
        assert calls[0]["run"] == before
    else:
        with pytest.raises(CancellationRequested if mode == "cancel" else ValueError):
            reconciliation.inspect_pending_root_reconciliation(repository, tmp_path, "run", cancellation_token=token)
    if mode == "race":
        original["run"]["maintenance_note"] = "concurrent"
    assert repository.record == original and not list(tmp_path.iterdir())
    assert len(calls) == (1 if mode in {"pending", "preclaim", "hash", "race"} else 0)
