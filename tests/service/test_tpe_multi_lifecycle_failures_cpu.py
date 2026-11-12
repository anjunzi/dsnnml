"""Automatic vector lifecycle closure of owned verification/import/training faults."""

import os
from functools import partial

import pytest

from dsnnml.service import tpe_multi_training_dispatch as dispatch
from dsnnml.service.tpe_failure import inspect_multi_training_retry_failure
from dsnnml.service.tpe_failure_completion import close_multi_training_retry_failure
from dsnnml.service.tpe_multi_lifecycle import execute_multi_tpe_lifecycle
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_retry_execution_cpu import _train
from tests.service.test_tpe_multi_retry_incomplete_cpu import _incomplete
from tests.service.test_tpe_multi_retry_preparation_failure_cpu import _fault_worker
from tests.service.test_tpe_multi_training_dispatch_cpu import source_and_retry


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("stage,mode,phase", [
    ("verification", "failed", "failed"),
    ("verification", "committed_unconfirmed", "committed_unconfirmed"),
    ("preparation", "failed", "failed"),
    ("preparation", "committed_unconfirmed", "committed_unconfirmed"),
    ("training", "failed", "failed"),
    ("training", "preclaim", "preclaim_stopped"),
    ("training", "uncommitted", "commit_uncertain"),
])
def test_actual_vector_lifecycle_closes_owned_training_retry_fault(tmp_path, monkeypatch, stage, mode, phase):
    repo, source_root, root, source = source_and_retry(tmp_path, monkeypatch)
    source_files = _files(source_root)
    worker = (partial(_fault_worker, stage=stage, mode=mode) if stage != "training" else
              partial(_train, completed=False, failed=True) if mode == "failed" else partial(_incomplete, mode=mode))
    monkeypatch.setattr(dispatch, "_" + stage + "_worker", worker)
    _forbid_writes(monkeypatch)
    final = execute_multi_tpe_lifecycle(repo, tmp_path, root.name)
    assert final == repo.get_run(root.name) and final["status"] == "failed"
    field = "tpe_supervised_settlement" if stage == "training" else "tpe_retry_preparation_settlement"
    bill = final[field]
    assert bill["phase"] == phase and bill["settlement_performed"] and not bill["recovery_authorized"]
    assert bill["charged_seconds"] > 0 and bill["reserved_epochs"] == (2 if stage == "verification" and mode == "failed" else 3)
    assert "tpe_delivery_reservation" not in final and not list(root.rglob("*.onnx"))
    if stage == "preparation":
        assert list(root.rglob("*.pt"))
    proof = inspect_multi_training_retry_failure(repo, tmp_path, root.name, closed=True)
    assert proof["charged_seconds"] == bill["charged_seconds"] and not proof["recovery_authorized"]
    files = _files(root)
    assert close_multi_training_retry_failure(repo, tmp_path, root.name, error=final["error"]) == (final, True)
    with pytest.raises(ValueError):
        execute_multi_tpe_lifecycle(repo, tmp_path, root.name)
    assert repo.get_run(root.name) == final and _files(root) == files
    assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files
