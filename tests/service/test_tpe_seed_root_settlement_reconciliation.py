"""Real stopped-settlement bookkeeping close, rollback and read-only replay."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_seed_root_finalization_supervision as finalization
from dsnnml.service import tpe_seed_root_settlement_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import OrderConflictError, ReadOnlyRunRepository
from dsnnml.service.tpe_seed_root_completion_verification import (
    execute_owned_root_completion_verification,
)
from dsnnml.service.tpe_seed_root_finalization_settlement import ROOT_FINALIZATION_SETTLEMENT_FIELD
from dsnnml.service.tpe_seed_root_settlement_reconciliation import (
    _report,
    inspect_pending_root_reconciliation,
    load_reconciled_root_settlement,
    reconcile_stopped_root_settlement,
)
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_root_completion import published_root
from tests.service.test_tpe_seed_root_completion_verification import _crash
from tests.service.test_tpe_seed_root_settlement_supervision import _claimed


@pytest.mark.parametrize("entry", [load_reconciled_root_settlement, reconcile_stopped_root_settlement])
def test_reconciliation_pre_cancellation_precedes_repository_access(tmp_path, entry):
    token = CancellationToken()
    token.request("cancel before reading")
    with pytest.raises(CancellationRequested):
        entry(object(), tmp_path, "run", cancellation_token=token)


@pytest.mark.parametrize("phase,remaining", [("failed", 20.), ("canceled", 1.), ("preclaim_stopped", 0.)])
def test_reconciliation_cost_counts_stopped_attempt_once(phase, remaining):
    observed = dict(pending={"observation": dict(phase=phase, charged_seconds=7., remaining_seconds=remaining,
                                                reserved_epochs=8)}, settlement_elapsed_seconds_upper_bound=3.)
    report = _report("run", {}, observed, 2., "2026-10-15T12:00:00+08:00")
    assert report["charged_seconds"] == 12.
    assert report["remaining_seconds"] == max(0., remaining - 5.)
    assert report["status"] == ("canceled" if phase == "canceled" else "failed")
    assert not report["recovery_authorized"] and not report["run_success_authorized"]


@pytest.mark.skipif(os.name != "nt", reason="Actual owned stopped-settlement reconciliation")
@pytest.mark.parametrize("mode", ["close", "commit_cancel"])
def test_stopped_settlement_reconciliation_is_single_use(tmp_path, monkeypatch, mode):
    repository = published_root(tmp_path, monkeypatch, timeout_seconds=300)
    execute_owned_root_completion_verification(repository, tmp_path, "run")
    _forbid_writes(monkeypatch)
    monkeypatch.setattr(finalization, "_root_finalization_worker", _crash)
    with pytest.raises(NodeExecutionError):
        finalization.execute_owned_root_finalization(repository, tmp_path, "run")
    monkeypatch.setattr(supervision, "_root_settlement_worker", _claimed)
    with pytest.raises(NodeExecutionError):
        supervision.execute_owned_root_finalization_settlement(repository, tmp_path, "run")
    root = tmp_path / "run"
    before, files = repository.get_run("run"), _files(root)
    # No exit proof means no reconciliation claim, even with a correct binding.
    path = supervision._paths(root)[2]
    held = path.with_suffix(".held")
    path.rename(held)
    with pytest.raises((ValueError, FileNotFoundError)):
        reconcile_stopped_root_settlement(repository, tmp_path, "run")
    assert repository.get_run("run") == before
    held.rename(path)
    token = CancellationToken()
    original_upsert = repository._upsert_run

    def cancel_commit(connection, run):
        original_upsert(connection, run)
        if run.get(ROOT_FINALIZATION_SETTLEMENT_FIELD, {}).get("phase") == "reconciled":
            token.request("cancel reconciliation before commit")

    if mode == "commit_cancel":
        monkeypatch.setattr(repository, "_upsert_run", cancel_commit)
        with pytest.raises(CancellationRequested):
            reconcile_stopped_root_settlement(repository, tmp_path, "run", cancellation_token=token)
        current = repository.get_run("run")
        assert current["status"] == "running"
        assert current[ROOT_FINALIZATION_SETTLEMENT_FIELD]["phase"] == "reconciling"
        assert current[ROOT_FINALIZATION_SETTLEMENT_FIELD]["before_run"] == before
        with pytest.raises(ValueError, match="unconsumed"):
            reconcile_stopped_root_settlement(repository, tmp_path, "run")
        with pytest.raises(ValueError, match="committed reconciliation"):
            load_reconciled_root_settlement(repository, tmp_path, "run")
        assert repository.get_run("run") == current and _files(root) == files
        reader = ReadOnlyRunRepository(repository.db_path)
        pending = inspect_pending_root_reconciliation(reader, tmp_path, "run")
        assert pending["phase"] == "reconciling" and pending["owner_liveness"] == "unproven"
        assert pending["reconciliation_elapsed_seconds"] is None
        assert not pending["settlement_performed"] and not pending["recovery_authorized"]
        assert not pending["run_success_authorized"]
        assert repository.get_run("run") == current and _files(root) == files
        return
    result = reconcile_stopped_root_settlement(repository, tmp_path, "run")
    current, report = result["run"], result["reconciliation"]
    assert current == repository.get_run("run") and current["status"] == "failed"
    assert report["before_run"] == before and report["phase"] == "reconciled"
    prior = report["observation"]["pending"]["observation"]
    stopped_cost, elapsed = report["stopped_settlement_elapsed_seconds_upper_bound"], report["reconciliation_elapsed_seconds"]
    assert report["charged_seconds"] == prior["charged_seconds"] + stopped_cost + elapsed
    assert report["remaining_seconds"] == max(0., prior["remaining_seconds"] - stopped_cost - elapsed)
    reader = ReadOnlyRunRepository(repository.db_path)
    assert load_reconciled_root_settlement(reader, tmp_path, "run") == result
    assert reconcile_stopped_root_settlement(reader, tmp_path, "run") == result
    assert repository.get_run("run") == current and _files(root) == files
    with pytest.raises(OrderConflictError, match="immutable"):
        repository.upsert_run({**current, "status": "running"})
    altered = {**current, ROOT_FINALIZATION_SETTLEMENT_FIELD: {**report, "charged_seconds": report["charged_seconds"] + 1}}
    with repository._connect() as connection:
        repository._upsert_run(connection, altered)
    with pytest.raises(ValueError, match="accounting"):
        load_reconciled_root_settlement(reader, tmp_path, "run")
    assert repository.get_run("run") == altered and _files(root) == files
