"""Read-only pending claim validation and authority fencing, without training."""

import copy

import pytest

from dsnnml.service import tpe_seed_root_finalization_settlement as settlement
from dsnnml.service.tpe_seed_root_completion_verification import ROOT_VERIFICATION_FIELD


class Reader:
    def __init__(self):
        before = {"job_id": "run", "status": "running", ROOT_VERIFICATION_FIELD: {"remaining_seconds": 300.}}
        claim = dict(version="seeded-tpe-root-finalization-settlement-v1", phase="settling", run_id="run",
                     before_run=before, recovery_authorized=False, run_success_authorized=False)
        self.record = {"order": {}, "run": {**before, settlement.ROOT_FINALIZATION_SETTLEMENT_FIELD: claim}}

    def get_run_with_order(self, run_id):
        assert run_id == "run"
        return copy.deepcopy(self.record)


@pytest.mark.parametrize("mode", ["valid", "race", "extra_claim", "changed_run", "recursive", "success"])
def test_pending_inspection_never_reclaims_or_repairs(tmp_path, monkeypatch, mode):
    repository = Reader()
    claim = repository.record["run"][settlement.ROOT_FINALIZATION_SETTLEMENT_FIELD]
    if mode == "extra_claim":
        claim["owner_dead"] = True
    elif mode == "changed_run":
        repository.record["run"]["status"] = "failed"
    elif mode == "recursive":
        claim["before_run"][settlement.ROOT_FINALIZATION_SETTLEMENT_FIELD] = {}
    original = copy.deepcopy(repository.record)
    calls = []

    def observe(reader, jobs_root, run_id, *, cancellation_token):
        calls.append(reader.get_run_with_order(run_id))
        if mode == "race":
            repository.record["run"]["maintenance_note"] = "concurrent change"
        return dict(phase="completed" if mode == "success" else "preclaim_stopped",
                    completion_committed=mode == "success")
    monkeypatch.setattr(settlement, "inspect_root_finalization", observe)
    if mode == "valid":
        result = settlement.inspect_pending_root_finalization_settlement(repository, tmp_path, "run")
        assert result["owner_liveness"] == "unproven"
        assert result["settlement_elapsed_seconds"] is None
        assert not result["recovery_authorized"] and not result["settlement_performed"]
        assert not result["run_success_authorized"]
    else:
        with pytest.raises(ValueError):
            settlement.inspect_pending_root_finalization_settlement(repository, tmp_path, "run")
    if mode == "race":
        original["run"]["maintenance_note"] = "concurrent change"
    assert repository.record == original
    assert len(calls) == (0 if mode in {"extra_claim", "changed_run", "recursive"} else 1)
