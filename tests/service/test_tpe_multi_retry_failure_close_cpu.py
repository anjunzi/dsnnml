"""Actual vector failed/canceled/preclaim closure and closed evidence reread."""

import json
import os
from dataclasses import replace
from functools import partial

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_retry_execution as execution
from dsnnml.service import tpe_retry_preparation_supervision as preparation
from dsnnml.service import tpe_retry_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_failure import inspect_multi_training_retry_failure
from dsnnml.service.tpe_failure_completion import close_multi_training_retry_failure
from dsnnml.service.tpe_retry_plan import plan_multi_tpe_retry
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_root_dispatch import _execute
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_retry_execution_cpu import _train, prepared_retry
from tests.service.test_tpe_multi_retry_incomplete_cpu import _incomplete


def _cancel(context):
    root = context.runtime.local_workspace().absolute()
    repo = ProductionOrderRepository(root.parent)
    source = repo.get_run(root.name)["source_job_id"]
    original = execution.execute_cnn_field
    class Stop:
        def __init__(self, token):
            self.token = token
        def raise_if_requested(self, point):
            if self.token is not None:
                self.token.raise_if_requested(point)
            if point == "cnn_epoch_complete":
                raise CancellationRequested("owned resumed training cancellation", point)
    def cancel(trial, **kwargs):
        return original(replace(trial, cancellation_token=Stop(trial.cancellation_token)), **kwargs)
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(execution, "execute_cnn_field", cancel)
        execution.execute_prepared_multi_tpe_retry(repo, root.parent, source, root.name, cancellation_token=context.cancellation_token)
    raise AssertionError("owned cancellation point was not reached")


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("mode", ["failed", "canceled", "preclaim"])
def test_actual_vector_failure_close_revalidates_real_terminal_lifecycle(tmp_path, monkeypatch, mode):
    repo, source, root, workspace, request, seal = prepared_retry(tmp_path, monkeypatch, False)
    source_files = _files(root)
    owner = supervision.MultiTPERetryStopRecorder(repo, request, source["order"], repo.get_run(workspace.name)[FIELD])
    runner = _cancel if mode == "canceled" else partial(_train, completed=False, failed=True)
    if mode == "preclaim":
        _execute(request, partial(_incomplete, mode="preclaim"), owner, owner.prepared["remaining_seconds"], None)
    else:
        expected_error = CancellationRequested if mode == "canceled" else NodeExecutionError
        with pytest.raises(expected_error):
            _execute(request, runner, owner, owner.prepared["remaining_seconds"], None)
    _forbid_writes(monkeypatch)
    bill, _ = supervision.settle_multi_retry_supervision(repo, request, source["order"], owner.prepared, preclaim=mode == "preclaim")
    before = repo.get_run(workspace.name)
    canceled = mode == "canceled"
    with pytest.raises(ValueError):
        close_multi_training_retry_failure(repo, tmp_path, workspace.name, error="wrong outcome", canceled=not canceled)
    assert repo.get_run(workspace.name) == before
    final, reused = close_multi_training_retry_failure(repo, tmp_path, workspace.name, error="owned stopped training", canceled=canceled)
    assert not reused and final["status"] == ("canceled" if canceled else "failed")
    assert final["tpe_supervised_settlement"] == bill and final[FIELD] == before[FIELD]
    assert json.loads((workspace / "status.json").read_text()) == final
    files = _files(workspace)
    report = inspect_multi_training_retry_failure(repo, tmp_path, workspace.name, closed=True, canceled=canceled)
    assert report["charged_seconds"] == bill["charged_seconds"] and report["reserved_epochs"] == 3
    assert not report["closure_authorized"] and not report["recovery_authorized"]
    history = preparation.inspect_multi_retry_preparation_history(repo, request, source["order"])
    assert not history["current_model_verified"] and not history["recovery_authorized"]
    with pytest.raises(ValueError):
        plan_multi_tpe_retry(repo, tmp_path, "run", workspace.name)
    assert close_multi_training_retry_failure(repo, tmp_path, workspace.name, error="owned stopped training", canceled=canceled) == (final, True)
    assert _files(workspace) == files and _files(root) == source_files and repo.get_run_with_order("run") == source
    (workspace / "status.json").write_text(json.dumps({**final, "status": "running"}))
    with pytest.raises(ValueError):
        inspect_multi_training_retry_failure(repo, tmp_path, workspace.name, closed=True, canceled=canceled)
    assert repo.get_run(workspace.name) == final
