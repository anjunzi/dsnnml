"""Real vector terminal and preparation-history reconciliation, no Run close."""

import os
from functools import partial

import pytest

from dsnnml.service import tpe_retry_preparation_supervision as preparation
from dsnnml.service import tpe_retry_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_root_dispatch import _execute
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_retry_execution_cpu import _train, prepared_retry


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("failed", [False, True])
def test_actual_vector_terminal_settlement_rechecks_history_and_keeps_worker_cost(tmp_path, monkeypatch, failed):
    repo, source, root, workspace, request, seal = prepared_retry(tmp_path, monkeypatch, False)
    source_files = _files(root)
    imported = repo.get_run(workspace.name)[FIELD]
    owner = supervision.MultiTPERetryStopRecorder(repo, request, source["order"], imported)
    if failed:
        with pytest.raises(NodeExecutionError):
            _execute(request, partial(_train, completed=False, failed=True), owner, owner.prepared["remaining_seconds"], None)
    else:
        _execute(request, partial(_train, completed=False, failed=False), owner, owner.prepared["remaining_seconds"], None)
    _forbid_writes(monkeypatch)
    before, files = repo.get_run(workspace.name), _files(workspace)
    history = preparation.inspect_multi_retry_preparation_history(repo, request, source["order"])
    assert history["execution_claimed"] and not history["current_model_verified"] and not history["recovery_authorized"]
    ready = owner.prepared
    report = supervision.inspect_multi_retry_settlement(repo, request, source["order"], ready)
    assert not report["settlement_performed"] and report["reserved_epochs"] == 3
    assert report["charged_seconds"] == ready["charged_seconds"] + report["execution_seconds_upper_bound"]
    assert report["charged_seconds"] >= before[FIELD]["charged_seconds"]
    assert report["remaining_seconds"] <= before[FIELD]["remaining_seconds"]
    assert repo.get_run(workspace.name) == before and _files(workspace) == files
    saved, reused = supervision.settle_multi_retry_supervision(repo, request, source["order"], ready)
    assert not reused and saved == {**report, "settlement_performed": True}
    assert saved["phase"] == ("failed" if failed else "trials_completed")
    assert supervision.settle_multi_retry_supervision(repo, request, source["order"], ready) == (saved, True)
    after = repo.get_run(workspace.name)
    assert after == {**before, "tpe_supervised_settlement": saved} and after["status"] == "running"
    assert _files(workspace) == files and _files(root) == source_files and repo.get_run_with_order("run") == source
    # A saved bill is not a cache that suppresses final evidence revalidation.
    path = workspace / "tpe/retry-terminal.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        supervision.settle_multi_retry_supervision(repo, request, source["order"], ready)
    assert repo.get_run(workspace.name) == after
