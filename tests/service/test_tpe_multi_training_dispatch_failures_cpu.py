"""Owned controller failures must settle before an independent lifecycle close."""

import os
from functools import partial

import pytest

from dsnnml.service import tpe_multi_training_dispatch as dispatch
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_failure import inspect_multi_training_retry_failure
from dsnnml.service.tpe_failure_completion import close_multi_training_retry_failure
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_retry_execution_cpu import _train
from tests.service.test_tpe_multi_retry_incomplete_cpu import _incomplete
from tests.service.test_tpe_multi_retry_preparation_failure_cpu import _fault_worker
from tests.service.test_tpe_multi_training_dispatch_cpu import source_and_retry


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("stage,mode,expected", [
    ("verification", "failed", "failed"),
    ("verification", "committed_unconfirmed", "committed_unconfirmed"),
    ("preparation", "failed", "failed"),
    ("preparation", "committed_unconfirmed", "committed_unconfirmed"),
    ("training", "failed", "failed"),
    ("training", "preclaim", "preclaim_stopped"),
    ("training", "uncommitted", "commit_uncertain"),
])
def test_actual_vector_controller_accounts_failed_stage_without_promoting_success(tmp_path, monkeypatch, stage, mode, expected):
    repo, source_root, root, source = source_and_retry(tmp_path, monkeypatch)
    source_files = _files(source_root)
    worker = (partial(_fault_worker, stage=stage, mode=mode) if stage != "training" else
              partial(_train, completed=False, failed=True) if mode == "failed" else partial(_incomplete, mode=mode))
    monkeypatch.setattr(dispatch, "_" + stage + "_worker", worker)
    _forbid_writes(monkeypatch)
    with pytest.raises(ValueError if mode == "preclaim" else NodeExecutionError) as raised:
        dispatch.execute_multi_training_retry_delivery(repo, tmp_path, root.name)
    assert not hasattr(raised.value, "tpe_settlement_error")
    run = repo.get_run(root.name)
    key = "tpe_supervised_settlement" if stage == "training" else "tpe_retry_preparation_settlement"
    bill = run[key]
    assert bill["phase"] == expected and bill["settlement_performed"]
    assert not bill["recovery_authorized"] and bill["charged_seconds"] > 0
    assert bill["reserved_epochs"] == (2 if stage == "verification" and mode == "failed" else 3)
    assert run["status"] == "running" and "tpe_delivery_reservation" not in run
    assert not list(root.rglob("*.onnx"))
    if stage == "preparation":
        assert any(name.endswith(".pt") for name in _files(root))
    files = _files(root)
    with pytest.raises(ValueError, match="relaunch"):
        dispatch.execute_multi_training_retry_delivery(repo, tmp_path, root.name)
    assert repo.get_run(root.name) == run and _files(root) == files
    proof = inspect_multi_training_retry_failure(repo, tmp_path, root.name)
    final, reused = close_multi_training_retry_failure(repo, tmp_path, root.name, error="owned dispatch failure")
    assert not reused and final["status"] == "failed" and final[key] == bill
    closed = inspect_multi_training_retry_failure(repo, tmp_path, root.name, closed=True)
    assert closed["charged_seconds"] == proof["charged_seconds"] == bill["charged_seconds"]
    assert closed["bill_sha256"] == proof["bill_sha256"]
    assert close_multi_training_retry_failure(repo, tmp_path, root.name, error="owned dispatch failure") == (final, True)
    assert _files(source_root) == source_files and repo.get_run_with_order("run") == source
