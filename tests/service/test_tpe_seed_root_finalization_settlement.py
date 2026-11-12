"""Actual abnormal root close, immutable accounting and interrupted commit."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_seed_root_finalization_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import OrderConflictError, ReadOnlyRunRepository
from dsnnml.service.tpe_seed_root_completion_verification import (
    execute_owned_root_completion_verification,
)
from dsnnml.service.tpe_seed_root_finalization_settlement import (
    ROOT_FINALIZATION_SETTLEMENT_FIELD,
    inspect_pending_root_finalization_settlement,
    load_settled_root_finalization,
    settle_root_finalization,
)
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_completion_verification import _CancelAtProof
from tests.service.test_tpe_seed_root_completion import published_root
from tests.service.test_tpe_seed_root_completion_verification import _crash
from tests.service.test_tpe_seed_root_finalization_supervision import (
    _paused_after_claim,
    _postcommit,
    _precommit,
)


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned abnormal finalization close")
@pytest.mark.parametrize("mode", ["preclaim", "interrupted", "canceled", "commit_cancel", "completed"])
def test_abnormal_finalization_settlement_closes_once_without_repair(tmp_path, monkeypatch, mode):
    repository = published_root(tmp_path, monkeypatch, timeout_seconds=300)
    execute_owned_root_completion_verification(repository, tmp_path, "run")
    root = tmp_path / "run"
    _forbid_writes(monkeypatch)
    monkeypatch.setattr(supervision, "_root_finalization_worker", {
        "preclaim": _crash, "interrupted": _precommit, "canceled": _paused_after_claim,
        "commit_cancel": _precommit, "completed": _postcommit,
    }[mode])
    token = _CancelAtProof(root / "test-completion-proof-paused") if mode == "canceled" else None
    with pytest.raises(CancellationRequested if mode == "canceled" else NodeExecutionError):
        supervision.execute_owned_root_finalization(repository, tmp_path, "run", cancellation_token=token)
    before, files = repository.get_run("run"), _files(root)
    if mode == "completed":
        with pytest.raises(ValueError, match="cannot close a completed"):
            settle_root_finalization(repository, tmp_path, "run")
        assert repository.get_run("run") == before and _files(root) == files
        return
    with pytest.raises(ValueError, match="read-only"):
        settle_root_finalization(repository, tmp_path, "run", read_only=True)
    token = CancellationToken()
    upsert = repository._upsert_run

    def cancel_commit(connection, run):
        upsert(connection, run)
        if run.get(ROOT_FINALIZATION_SETTLEMENT_FIELD, {}).get("phase") == "settled":
            token.request("cancel before abnormal finalization settlement commit")
    if mode == "commit_cancel":
        monkeypatch.setattr(repository, "_upsert_run", cancel_commit)
        with pytest.raises(CancellationRequested):
            settle_root_finalization(repository, tmp_path, "run", cancellation_token=token)
        current = repository.get_run("run")
        assert current["status"] == "running"
        assert current[ROOT_FINALIZATION_SETTLEMENT_FIELD]["phase"] == "settling"
        assert current[ROOT_FINALIZATION_SETTLEMENT_FIELD]["before_run"] == before
        with pytest.raises(ValueError, match="consumed"):
            settle_root_finalization(repository, tmp_path, "run")
        with pytest.raises(ValueError, match="committed settlement"):
            load_settled_root_finalization(repository, tmp_path, "run")
        assert repository.get_run("run") == current and _files(root) == files
        reader = ReadOnlyRunRepository(repository.db_path)
        pending = inspect_pending_root_finalization_settlement(reader, tmp_path, "run")
        assert pending["phase"] == "settling"
        assert pending["observation"]["phase"] == "finalization_interrupted"
        assert pending["owner_liveness"] == "unproven"
        assert pending["settlement_elapsed_seconds"] is None
        assert not pending["settlement_performed"] and not pending["recovery_authorized"]
        assert not pending["run_success_authorized"]
        assert repository.get_run("run") == current and _files(root) == files
        return
    report = settle_root_finalization(repository, tmp_path, "run")
    current = repository.get_run("run")
    assert current["status"] == ("canceled" if mode == "canceled" else "failed")
    assert report["before_run"] == before and current[ROOT_FINALIZATION_SETTLEMENT_FIELD] == report
    assert report["phase"] == "settled" and report["settlement_performed"]
    assert not report["recovery_authorized"] and not report["run_success_authorized"]
    assert report["settlement_elapsed_seconds"] > 0
    observed = report["observation"]
    assert observed["phase"] == {"preclaim": "preclaim_stopped", "interrupted": "finalization_interrupted",
                                 "canceled": "canceled"}[mode]
    assert report["charged_seconds"] == observed["charged_seconds"] + report["settlement_elapsed_seconds"]
    assert report["remaining_seconds"] == max(0., observed["remaining_seconds"] - report["settlement_elapsed_seconds"])
    assert _files(root) == files
    reader = ReadOnlyRunRepository(repository.db_path)
    assert load_settled_root_finalization(reader, tmp_path, "run") == dict(run=current, settlement=report)
    assert settle_root_finalization(reader, tmp_path, "run", read_only=True) == report
    assert repository.get_run("run") == current and _files(root) == files
    with pytest.raises(OrderConflictError, match="immutable"):
        repository.upsert_run({**current, "status": "running"})
    assert repository.get_run("run") == current
    # The protected accounting must still be independently validated on reload.
    altered = {**current, ROOT_FINALIZATION_SETTLEMENT_FIELD: {**report, "remaining_seconds": report["remaining_seconds"] + 1}}
    with repository._connect() as connection:
        repository._upsert_run(connection, altered)
    with pytest.raises(ValueError, match="accounting"):
        load_settled_root_finalization(reader, tmp_path, "run")
    assert repository.get_run("run") == altered and _files(root) == files
