"""Actual SQLite rollback/fences with synthetic proof and deterministic clocks."""

import copy
from types import SimpleNamespace

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_cnn_execution
from dsnnml.service import tpe_seed_root_settlement_reconciliation as reconciliation
from dsnnml.service.order_repository import AuthorityChangedError
from dsnnml.service.tpe_seed_root_completion_verification import ROOT_VERIFICATION_FIELD
from dsnnml.service.tpe_seed_root_finalization_settlement import ROOT_FINALIZATION_SETTLEMENT_FIELD
from tests.service.test_tpe_seed_root_execution import registered_root


@pytest.mark.parametrize("mode", ["normal", "race_before", "race_after", "file_after", "proof_after",
                                 "cancel_before", "cancel_after", "timeout_after"])
def test_reconciliation_fences_and_rollback_preserve_actual_state(tmp_path, monkeypatch, mode):
    repository = registered_root(tmp_path)
    before = repository.get_run("run")
    before[ROOT_VERIFICATION_FIELD] = {"remaining_seconds": 300.}
    before[ROOT_FINALIZATION_SETTLEMENT_FIELD] = {"phase": "settling"}
    with repository._connect() as connection:
        repository._upsert_run(connection, before)
    root = tmp_path / "run"
    evidence = root / "test-evidence"
    evidence.write_bytes(b"original")
    monkeypatch.setattr(reconciliation, "_evidence_paths", lambda root: [evidence])
    monkeypatch.setattr(reconciliation, "_paths", lambda root: [])
    monkeypatch.setattr(reconciliation, "_final_files", lambda root: (False, {}))
    clock = [100.]
    monkeypatch.setattr(tpe_cnn_execution, "time", SimpleNamespace(monotonic=lambda: clock[0]))
    token = CancellationToken()
    calls = []
    observation = dict(pending={"observation": dict(phase="failed", charged_seconds=10., remaining_seconds=200.,
                                                   reserved_epochs=8)}, settlement_elapsed_seconds_upper_bound=3.)

    def inspect(reader, jobs_root, run_id, *, cancellation_token):
        calls.append(reader.get_run_with_order(run_id))
        point = "before" if len(calls) == 1 else "after"
        if mode == "race_" + point:
            current = repository.get_run("run")
            with repository._connect() as connection:
                repository._upsert_run(connection, {**current, "maintenance_note": "concurrent"})
        if mode == "cancel_" + point:
            token.request("cancel reconciliation")
        if point == "after" and mode == "timeout_after":
            clock[0] += 300.
        if point == "after" and mode == "file_after":
            evidence.write_bytes(b"concurrent file")
        actual = copy.deepcopy(observation)
        if point == "after" and mode == "proof_after":
            actual["settlement_elapsed_seconds_upper_bound"] += 1
        return actual

    monkeypatch.setattr(reconciliation, "inspect_stopped_pending_root_settlement", inspect)
    if mode == "normal":
        result = reconciliation.reconcile_stopped_root_settlement(repository, tmp_path, "run", cancellation_token=token)
        assert result["run"]["status"] == "failed" and len(calls) == 2
        assert result["reconciliation"]["charged_seconds"] == 13.
        assert repository.get_run("run") == result["run"]
    else:
        error = (AuthorityChangedError if mode.startswith("race_") else CancellationRequested
                 if mode.startswith("cancel_") else TimeoutError if mode == "timeout_after" else ValueError)
        with pytest.raises(error):
            reconciliation.reconcile_stopped_root_settlement(repository, tmp_path, "run", cancellation_token=token)
        current = repository.get_run("run")
        assert current["status"] == "running"
        claim = current[ROOT_FINALIZATION_SETTLEMENT_FIELD]
        assert claim["phase"] == ("settling" if mode.endswith("before") else "reconciling")
        if mode.endswith("after"):
            assert claim["before_run"] == before
            assert "charged_seconds" not in claim
            with pytest.raises(ValueError, match="unconsumed"):
                reconciliation.reconcile_stopped_root_settlement(repository, tmp_path, "run")
        if mode.startswith("race_"):
            assert current["maintenance_note"] == "concurrent"
        assert len(calls) == (1 if mode.endswith("before") else 2)
    assert evidence.read_bytes() == (b"concurrent file" if mode == "file_after" else b"original")
