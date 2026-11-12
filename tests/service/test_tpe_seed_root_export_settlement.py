"""Actual root export proof, idempotent billing, readonly reload and tampering."""

import os
from pathlib import Path

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_seed_root_export_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_seed_root_delivery import reserve_seeded_root_delivery
from dsnnml.service.tpe_seed_root_execution import execute_owned_seeded_root
from dsnnml.service.tpe_seed_root_export_settlement import (
    ROOT_EXPORT_SETTLEMENT_FIELD,
    settle_root_export,
)
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_seed_root_execution import registered_root
from tests.service.test_tpe_seed_root_export_supervision import _failed_export


@pytest.mark.skipif(os.name != "nt", reason="Actual owned CPU root export settlement")
@pytest.mark.parametrize("mode", ["success", "failure"])
def test_root_export_settlement_is_proved_and_idempotent(tmp_path, monkeypatch, mode):
    repository = registered_root(tmp_path)
    execute_owned_seeded_root(repository, tmp_path, "run")
    reserved = reserve_seeded_root_delivery(repository, tmp_path, "run")
    if mode == "failure":
        monkeypatch.setattr(supervision, "_root_export_worker", _failed_export)
        with pytest.raises(NodeExecutionError) as failure:
            supervision.execute_owned_root_export(repository, tmp_path, "run")
        stopped = failure.value.seeded_root_export_stopped
    else:
        result = supervision.execute_owned_root_export(repository, tmp_path, "run")
        stopped = result["stopped"]
    root = tmp_path / "run"
    # Controlled fixture removal exercises missing-report and commit rollback.
    # Actual dispatch above must already have auto-settled the same evidence.
    automatic = repository.get_run("run")[ROOT_EXPORT_SETTLEMENT_FIELD]
    with repository._connect() as connection:
        repository._upsert_run(connection, {k: v for k, v in repository.get_run("run").items()
                                           if k != ROOT_EXPORT_SETTLEMENT_FIELD})
    files, original = _files(root), repository.get_run("run")
    reader = ReadOnlyRunRepository(repository.db_path)
    _forbid_writes(monkeypatch)
    with pytest.raises(ValueError, match="committed settlement"):
        settle_root_export(reader, tmp_path, "run", read_only=True)
    token = CancellationToken()
    upsert = repository._upsert_run

    def cancel_commit(connection, value):
        upsert(connection, value)
        if ROOT_EXPORT_SETTLEMENT_FIELD in value:
            token.request("cancel root settlement commit")
    monkeypatch.setattr(repository, "_upsert_run", cancel_commit)
    with pytest.raises(CancellationRequested):
        settle_root_export(repository, tmp_path, "run", cancellation_token=token)
    assert repository.get_run("run") == original
    monkeypatch.setattr(repository, "_upsert_run", upsert)
    report = settle_root_export(repository, tmp_path, "run")
    assert report == automatic
    assert report["phase"] == ("exported" if mode == "success" else "failed")
    assert report["execution_seconds_upper_bound"] == stopped["elapsed_seconds_upper_bound"]
    assert report["charged_seconds"] == reserved["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
    assert report["reserved_epochs"] == 8 and not report["publication_authorized"]
    assert settle_root_export(repository, tmp_path, "run") == report
    assert settle_root_export(reader, tmp_path, "run", read_only=True) == report
    current = repository.get_run("run")
    assert current == {**original, ROOT_EXPORT_SETTLEMENT_FIELD: report}
    assert _files(root) == files and current["status"] == "running"
    if mode == "success":
        model = Path(result["result"]["artifacts"]["model"])
        model.write_bytes(model.read_bytes() + b"changed exported bytes")
        changed = _files(root)
        with pytest.raises(ValueError, match="artifact bytes"):
            settle_root_export(reader, tmp_path, "run", read_only=True)
        assert _files(root) == changed and repository.get_run("run") == current
