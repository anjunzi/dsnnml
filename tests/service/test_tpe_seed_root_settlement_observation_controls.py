"""Deterministic cancellation and observation clocks; no training or disk writes."""

import copy
from types import SimpleNamespace

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_cnn_execution
from dsnnml.service import tpe_seed_root_finalization_settlement as settlement
from dsnnml.service.tpe_seed_root_completion_verification import ROOT_VERIFICATION_FIELD
from tests.service.test_tpe_seed_root_pending_settlement import Reader


@pytest.mark.parametrize("entry", [settlement.inspect_pending_root_finalization_settlement,
                                  settlement.load_settled_root_finalization, settlement.settle_root_finalization])
def test_cancel_before_any_repository_access(entry, tmp_path):
    token = CancellationToken()
    token.request("already canceled")
    with pytest.raises(CancellationRequested, match="already canceled"):
        entry(object(), tmp_path, "run", cancellation_token=token)
    assert not list(tmp_path.iterdir())


@pytest.mark.parametrize("mode", ["read_timeout", "proof_timeout", "read_cancel", "proof_cancel", "parent_timeout"])
def test_pending_observation_uses_one_clock_and_preserves_claim(tmp_path, monkeypatch, mode):
    repository = Reader()
    original = copy.deepcopy(repository.record)
    clock = [100.]
    monkeypatch.setattr(tpe_cnn_execution, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    token = CancellationToken()
    parent = tpe_cnn_execution._Deadline(1., token) if mode == "parent_timeout" else token
    read = repository.get_run_with_order
    reads, proofs = [], []

    def read_record(run_id):
        reads.append(run_id)
        if len(reads) == 1:
            if mode == "read_timeout":
                clock[0] += 300.
            if mode == "read_cancel":
                token.request("cancel during initial read")
        return read(run_id)

    def observe(reader, jobs_root, run_id, *, cancellation_token):
        proofs.append(reader.get_run_with_order(run_id))
        if mode == "proof_cancel":
            token.request("cancel during historical proof")
        else:
            clock[0] += 1. if mode == "parent_timeout" else 300.
        return dict(phase="preclaim_stopped", completion_committed=False)

    monkeypatch.setattr(repository, "get_run_with_order", read_record)
    monkeypatch.setattr(settlement, "inspect_root_finalization", observe)
    error = CancellationRequested if mode.endswith("cancel") else TimeoutError
    with pytest.raises(error):
        settlement.inspect_pending_root_finalization_settlement(repository, tmp_path, "run", cancellation_token=parent)
    assert len(proofs) == (0 if mode.startswith("read_") else 1)
    assert repository.record == original and not list(tmp_path.iterdir())


@pytest.mark.parametrize("remaining", [0, -1, True, None, float("inf"), float("nan"), 3601])
def test_pending_observation_rejects_invalid_budget_before_proof(tmp_path, monkeypatch, remaining):
    repository = Reader()
    repository.record["run"][ROOT_VERIFICATION_FIELD]["remaining_seconds"] = remaining
    original = copy.deepcopy(repository.record)

    def forbidden(*args, **kwargs):
        pytest.fail("invalid observation budget reached historical proof")

    monkeypatch.setattr(settlement, "inspect_root_finalization", forbidden)
    with pytest.raises(ValueError):
        settlement.inspect_pending_root_finalization_settlement(repository, tmp_path, "run")
    assert repository.record == original and not list(tmp_path.iterdir())
