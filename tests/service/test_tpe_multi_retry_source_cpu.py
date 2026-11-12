"""Actual third-generation vector planning from closed cumulative training bills."""

import os
from functools import partial

import pytest

from dsnnml.service import tpe_retry_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_failure_completion import close_multi_training_retry_failure
from dsnnml.service.tpe_retry_plan import plan_multi_tpe_retry
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_root_dispatch import _execute
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_retry_execution_cpu import _train, prepared_retry
from tests.service.test_tpe_multi_retry_incomplete_cpu import _incomplete
from tests.service.test_tpe_multi_retry_registration import _status
from tests.service.test_tpe_retry_registration import child


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("preclaim", [False, True])
def test_actual_third_generation_plan_retains_all_prior_replay_cost(tmp_path, monkeypatch, preclaim):
    repo, source, root, workspace, request, _ = prepared_retry(tmp_path, monkeypatch, False)
    owner = supervision.MultiTPERetryStopRecorder(repo, request, source["order"], repo.get_run(workspace.name)[FIELD])
    if preclaim:
        _execute(request, partial(_incomplete, mode="preclaim"), owner, owner.prepared["remaining_seconds"], None)
    else:
        with pytest.raises(NodeExecutionError):
            _execute(request, partial(_train, completed=False, failed=True), owner, owner.prepared["remaining_seconds"], None)
    _forbid_writes(monkeypatch)
    bill, _ = supervision.settle_multi_retry_supervision(repo, request, source["order"], owner.prepared, preclaim=preclaim)
    close_multi_training_retry_failure(repo, tmp_path, workspace.name, error="owned second-generation failure")
    parent = repo.get_run_with_order(workspace.name)
    third = child(parent, "third-plan")
    repo.reserve_retry(source=parent, initial_run=third)
    target = tmp_path / third["job_id"]
    _status(repo, target, third, "running")
    before = _files(tmp_path)
    plan = plan_multi_tpe_retry(repo, tmp_path, workspace.name, target.name)
    assert plan["authority"]["source_kind"] == "supervised_retry"
    assert plan["authority"]["charged_seconds"] == bill["charged_seconds"]
    assert plan["authority"]["remaining_seconds"] == bill["remaining_seconds"]
    assert plan["prior_reserved_epochs"] == 3
    assert plan["replay_reserved_epochs"] == (1 if preclaim else 0)
    assert plan["planned_reserved_epochs"] == (4 if preclaim else 3)
    assert not plan["recovery_authorized"] and not plan["reservation_performed"]
    assert _files(tmp_path) == before
    assert repo.get_run_with_order("run") == source and repo.get_run_with_order(workspace.name) == parent
    # Completed closure is not a cache: re-read the original ancestor stop bytes.
    stop = root / "tpe-supervised-exit.json"
    raw = stop.read_bytes()
    stop.write_bytes(raw + b" ")
    with pytest.raises(ValueError):
        plan_multi_tpe_retry(repo, tmp_path, workspace.name, target.name)
    assert repo.get_run_with_order(workspace.name) == parent
