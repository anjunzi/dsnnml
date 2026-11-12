"""Actual owned stops at four vector execution/commit boundaries."""

import os
from dataclasses import replace
from functools import partial

import pytest

from dsnnml.service import tpe_retry_execution as execution
from dsnnml.service import tpe_retry_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionResult
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_root_dispatch import _execute
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_retry_execution_cpu import prepared_retry


def _incomplete(context, *, mode):
    if mode == "preclaim":
        return NodeExecutionResult(outputs={"owned_test_stop": True})
    root = context.runtime.local_workspace().absolute()
    repo = ProductionOrderRepository(root.parent)
    source = repo.get_run(root.name)["source_job_id"]
    publish = execution._publish
    train = execution.execute_cnn_field

    def fault_publish(path, value):
        if mode == "claimed" and path.name == "retry-start.json":
            os._exit(85)  # Exit only this test's owned child before publishing start.
        result = publish(path, value)
        if mode == "uncommitted" and path.name == "retry-terminal.json":
            os._exit(85)  # Terminal bytes exist, SQLite has not been committed.
        return result

    class Stop:
        def __init__(self, token):
            self.token = token

        def raise_if_requested(self, point):
            if self.token is not None:
                self.token.raise_if_requested(point)
            if mode == "interrupted" and point == "cnn_epoch_complete":
                os._exit(85)  # Preserve actual advanced checkpoint without a terminal.

    def fault_train(trial, **kwargs):
        assert kwargs.get("_required_progress") == (1, 0)
        return train(replace(trial, cancellation_token=Stop(trial.cancellation_token)), **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(execution, "_publish", fault_publish)
        patch.setattr(execution, "execute_cnn_field", fault_train)
        execution.execute_prepared_multi_tpe_retry(repo, root.parent, source, root.name,
                                                   cancellation_token=context.cancellation_token)
    raise AssertionError("owned fault point was not reached")


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("mode", ["preclaim", "claimed", "interrupted", "uncommitted"])
def test_actual_vector_incomplete_stop_is_billed_without_promoting_success(tmp_path, monkeypatch, mode):
    repo, source, root, workspace, request, seal = prepared_retry(tmp_path, monkeypatch, False)
    source_files = _files(root)
    owner = supervision.MultiTPERetryStopRecorder(repo, request, source["order"], repo.get_run(workspace.name)[FIELD])
    if mode == "preclaim":
        _execute(request, partial(_incomplete, mode=mode), owner, owner.prepared["remaining_seconds"], None)
    else:
        with pytest.raises(NodeExecutionError):
            _execute(request, partial(_incomplete, mode=mode), owner, owner.prepared["remaining_seconds"], None)
    _forbid_writes(monkeypatch)
    before, files = repo.get_run(workspace.name), _files(workspace)
    ready = owner.prepared
    stopped = supervision.inspect_multi_retry_stopped(request, source["order"], ready)
    assert stopped["exitcode"] == (0 if mode == "preclaim" else 85) and not stopped["timed_out"]
    assert before[FIELD]["phase"] == ("prepared" if mode == "preclaim" else "executing")
    assert (workspace / "tpe/retry-start.json").exists() == (mode in {"interrupted", "uncommitted"})
    assert (workspace / "tpe/retry-terminal.json").exists() == (mode == "uncommitted")
    with pytest.raises((ValueError, OSError)):
        supervision.settle_multi_retry_supervision(repo, request, source["order"], ready)
    assert repo.get_run(workspace.name) == before and _files(workspace) == files
    flags = ({"preclaim": True} if mode == "preclaim" else {"uncommitted": True}
             if mode == "uncommitted" else {"interrupted": True})
    bill, reused = supervision.settle_multi_retry_supervision(repo, request, source["order"], ready, **flags)
    assert not reused and not bill["recovery_authorized"]
    assert bill["phase"] == {"preclaim": "preclaim_stopped", "claimed": "claimed_unstarted",
                             "interrupted": "interrupted", "uncommitted": "commit_uncertain"}[mode]
    assert bill["charged_seconds"] == ready["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
    assert bill["remaining_seconds"] < ready["remaining_seconds"] and bill["reserved_epochs"] == 3
    assert supervision.settle_multi_retry_supervision(repo, request, source["order"], ready, **flags) == (bill, True)
    after = repo.get_run(workspace.name)
    assert after == {**before, "tpe_supervised_settlement": bill} and after["status"] == "running"
    with pytest.raises(OrderConflictError):
        execution.execute_prepared_multi_tpe_retry(repo, tmp_path, "run", workspace.name)
    assert _files(workspace) == files and _files(root) == source_files and repo.get_run_with_order("run") == source
    path = workspace / "tpe-retry-supervised-exit.json"
    path.write_bytes(path.read_bytes() + b" ")
    with pytest.raises(ValueError):
        supervision.settle_multi_retry_supervision(repo, request, source["order"], ready, **flags)
    assert repo.get_run(workspace.name) == after
