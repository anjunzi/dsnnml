"""Actual owned vector continuation; no delivery or successful Run lifecycle."""

import os
from dataclasses import replace
from functools import partial

import pytest

from dsnnml.service import tpe_multi_root_dispatch as dispatch
from dsnnml.service import tpe_retry_execution as execution
from dsnnml.service import tpe_retry_preparation_supervision as preparation
from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest, NodeExecutionResult
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from dsnnml.service.tpe_failure_completion import close_multi_root_training_failure
from dsnnml.service.tpe_journal import TPEProposalJournal
from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_retry_supervision import (
    MultiTPERetryStopRecorder,
    inspect_multi_retry_stopped,
    load_multi_retry_prepared,
)
from dsnnml.service.tpe_root_dispatch import _execute
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_retry_import_cpu import _import
from tests.service.test_tpe_multi_retry_plan import _stop
from tests.service.test_tpe_multi_retry_registration import _status
from tests.service.test_tpe_multi_retry_verification_cpu import _verify
from tests.service.test_tpe_multi_root_dispatch import setup
from tests.service.test_tpe_retry_registration import child


def _train(context, *, completed, failed):
    root = context.runtime.local_workspace().absolute()
    repo = ProductionOrderRepository(root.parent)
    source = repo.get_run(root.name)["source_job_id"]
    original = execution.execute_cnn_field
    calls = []

    class Fault:
        def __init__(self, token):
            self.token = token

        def raise_if_requested(self, point):
            if self.token is not None:
                self.token.raise_if_requested(point)
            if failed and point == "cnn_epoch_complete":
                raise OSError("owned resumed epoch failure")

    def resume(trial, **kwargs):
        calls.append(kwargs.get("_required_progress"))
        assert calls == [(1, 0)] and kwargs["_selection_only"] is True
        return original(replace(trial, cancellation_token=Fault(trial.cancellation_token)), **kwargs)

    with pytest.MonkeyPatch.context() as patch:
        if completed:
            _forbid_writes(patch)
        patch.setattr(execution, "execute_cnn_field", resume)
        result = execution.execute_prepared_multi_tpe_retry(repo, root.parent, source, root.name,
                                                            cancellation_token=context.cancellation_token)
        assert calls == ([] if completed else [(1, 0)])
    return NodeExecutionResult(outputs=result["terminal"])


def prepared_retry(tmp_path, monkeypatch, completed, *, max_reserved_epochs=256):
    repo, root = setup(tmp_path, max_reserved_epochs=max_reserved_epochs)
    monkeypatch.setattr(dispatch, "_search_worker", partial(_stop, completed=completed))
    with pytest.raises(NodeExecutionError):
        dispatch.execute_multi_root_delivery(repo, tmp_path, "run")
    close_multi_root_training_failure(repo, tmp_path, "run", error="owned checkpoint stop")
    source = repo.get_run_with_order("run")
    target = child(source, "execute-cpu")
    repo.reserve_retry(source=source, initial_run=target)
    workspace = tmp_path / target["job_id"]
    _status(repo, workspace, target, "running")
    context = prepare_multi_tpe_order(source["order"], workspace, workspace.name)["context"]
    request = NodeExecutionRequest(f"{workspace.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    verification = preparation.MultiTPERetryVerificationStopRecorder(repo, request, source["order"])
    _execute(request, partial(_verify, crashed=False), verification, 30., None)
    entry, _ = preparation.seal_multi_retry_verification_success(repo, request, source["order"], verification.baseline)
    importer = preparation.MultiTPERetryPreparationStopRecorder(repo, request, source["order"], stage="preparation")
    _execute(request, partial(_import, fault=None), importer, entry["report"]["remaining_seconds"], None)
    seal, _ = preparation.seal_multi_retry_import_success(repo, request, source["order"], importer.baseline)
    return repo, source, root, workspace, request, seal


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("completed,failed", [(False, False), (True, False), (False, True)])
def test_actual_vector_retry_continues_exact_progress_once(tmp_path, monkeypatch, completed, failed):
    repo, source, root, workspace, request, seal = prepared_retry(tmp_path, monkeypatch, completed)
    before, source_files = repo.get_run(workspace.name), _files(root)
    ready = preparation.load_multi_retry_execution_prepared(repo, request, source["order"])
    assert ready["charged_seconds"] == seal["report"]["charged_seconds"]
    owner = MultiTPERetryStopRecorder(repo, request, source["order"], before[FIELD])
    if failed:
        with pytest.raises(NodeExecutionError):
            _execute(request, partial(_train, completed=completed, failed=True), owner, ready["remaining_seconds"], None)
    else:
        _execute(request, partial(_train, completed=completed, failed=False), owner, ready["remaining_seconds"], None)
    _forbid_writes(monkeypatch)
    stopped = inspect_multi_retry_stopped(request, source["order"], ready)
    assert stopped["elapsed_seconds_upper_bound"] > 0 and not stopped["recovery_authorized"]
    assert not stopped["timed_out"]
    assert load_multi_retry_prepared(repo, request, source["order"]) == ready
    run = repo.get_run(workspace.name)
    terminal = run[FIELD]
    assert terminal["phase"] == ("failed" if failed else "trials_completed")
    assert terminal["reserved_epochs"] == (2 if completed else 3)
    assert terminal["replay_reserved_epochs"] == (0 if completed else 1)
    assert terminal["charged_seconds"] > ready["charged_seconds"] and terminal["remaining_seconds"] < ready["remaining_seconds"]
    assert terminal["execution_elapsed_seconds"] <= stopped["elapsed_seconds_upper_bound"]
    journal = TPEProposalJournal(workspace / "tpe/journal", ready["plan"]["authority"]["identity"]).read()
    assert journal["sha256"] == terminal["journal_sha256"]
    if not failed:
        assert len(journal["state"]["history"]) == 1
        event = journal["state"]["history"][0]
        assert event["kind"] == "completed" and len(event["value"]) == 2
    assert run["status"] == "running" and "tpe_supervised_settlement" not in run
    assert not any(key in run for key in ("tpe_delivery_reservation", "tpe_publication", "tpe_completion"))
    files = _files(workspace)
    with pytest.raises(OrderConflictError):
        execution.execute_prepared_multi_tpe_retry(repo, tmp_path, "run", workspace.name)
    assert repo.get_run(workspace.name) == run and _files(workspace) == files
    assert repo.get_run_with_order("run") == source and _files(root) == source_files
