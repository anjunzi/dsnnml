"""Owned vector preparation failures, closed cost history and numerical ancestor selection."""

import os
from functools import partial

import pytest

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service import tpe_multi_root_dispatch as dispatch
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service import tpe_retry_supervision as training
from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest, NodeExecutionResult
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_failure_completion import (
    close_multi_root_training_failure,
    close_multi_training_retry_failure,
)
from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order
from dsnnml.service.tpe_retry_plan import plan_multi_tpe_retry
from dsnnml.service.tpe_retry_preparation import prepare_multi_tpe_retry_dispatch
from dsnnml.service.tpe_retry_reservation import FIELD, reserve_multi_tpe_retry
from dsnnml.service.tpe_root_dispatch import _execute
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_retry_execution_cpu import _train
from tests.service.test_tpe_multi_retry_import_cpu import _import
from tests.service.test_tpe_multi_retry_plan import _stop
from tests.service.test_tpe_multi_retry_registration import _status
from tests.service.test_tpe_multi_retry_verification_cpu import _verify
from tests.service.test_tpe_multi_root_dispatch import setup
from tests.service.test_tpe_retry_registration import child


def _fault_worker(context, *, stage, mode, canceled=False):
    if mode == "unclaimed":
        return NodeExecutionResult(outputs={})
    root = context.runtime.local_workspace().absolute()
    repo = ProductionOrderRepository(root.parent)
    source = repo.get_run(root.name)["source_job_id"]
    point = "tpe_retry_plan_candidate" if stage == "verification" else "tpe_checkpoint_import_after_validation"
    class Fault:
        def raise_if_requested(self, name):
            if context.cancellation_token is not None:
                context.cancellation_token.raise_if_requested(name)
            if name != point or mode == "committed_unconfirmed":
                return
            if mode == "interrupted":
                os._exit(85)  # Only this test's owned child.
            if canceled:
                raise CancellationRequested("owned preparation cancellation", name)
            raise OSError("owned preparation failure")
    function = reserve_multi_tpe_retry if stage == "verification" else prepare_multi_tpe_retry_dispatch
    with pytest.MonkeyPatch.context() as patch:
        _forbid_writes(patch)
        function(repo, root.parent, source, root.name, cancellation_token=Fault())
    if mode == "committed_unconfirmed":
        os._exit(85)  # Preserve committed result but no trustworthy normal completion.
    raise AssertionError("owned failure point was not reached")


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("mode,canceled", [("unclaimed", False), ("interrupted", False), ("failed", False),
                                         ("committed_unconfirmed", False), ("failed", True)])
def test_actual_vector_preparation_failure_closes_without_approving_partial_import(tmp_path, monkeypatch, stage, mode, canceled):
    repo, root = setup(tmp_path)
    monkeypatch.setattr(dispatch, "_search_worker", partial(_stop, completed=False))
    with pytest.raises(NodeExecutionError):
        dispatch.execute_multi_root_delivery(repo, tmp_path, "run")
    close_multi_root_training_failure(repo, tmp_path, "run", error="owned first epoch stop")
    source = repo.get_run_with_order("run")
    proposal = child(source, "preparation-failure")
    repo.reserve_retry(source=source, initial_run=proposal)
    workspace = tmp_path / proposal["job_id"]
    _status(repo, workspace, proposal, "running")
    context = prepare_multi_tpe_order(source["order"], workspace, workspace.name)["context"]
    request = NodeExecutionRequest(f"{workspace.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    _forbid_writes(monkeypatch)
    source_files = _files(root)
    owner = supervision.MultiTPERetryPreparationStopRecorder(repo, request, source["order"], stage="verification")
    seconds = 30.
    if stage == "preparation":
        _execute(request, partial(_verify, crashed=False), owner, seconds, None)
        entry, _ = supervision.seal_multi_retry_verification_success(repo, request, source["order"], owner.baseline)
        seconds = entry["report"]["remaining_seconds"]
        owner = supervision.MultiTPERetryPreparationStopRecorder(repo, request, source["order"], stage=stage)
    worker = partial(_fault_worker, stage=stage, mode=mode, canceled=canceled)
    if mode == "unclaimed":
        _execute(request, worker, owner, seconds, None)
    else:
        with pytest.raises(CancellationRequested if canceled else NodeExecutionError):
            _execute(request, worker, owner, seconds, None)
    if mode == "committed_unconfirmed":
        seal = supervision.seal_multi_retry_verification_success if stage == "verification" else supervision.seal_multi_retry_import_success
        with pytest.raises(ValueError):
            seal(repo, request, source["order"], owner.baseline)
    original = repo.get_run(workspace.name)
    partial_files = _files(workspace)
    if stage == "preparation" and mode != "unclaimed":
        assert any(name.endswith(".pt") for name in partial_files)
    bill, reused = supervision.settle_multi_retry_preparation_failure(repo, request, source["order"], owner.baseline, stage=stage, mode=mode)
    assert not reused and bill["phase"] == mode
    epochs = 2 if stage == "verification" and mode != "committed_unconfirmed" else 3
    assert bill["reserved_epochs"] == epochs and bill["charged_seconds"] > bill["stage_seconds_upper_bound"]
    assert not bill["import_authorized"] and not bill["recovery_authorized"]
    assert supervision.settle_multi_retry_preparation_failure(repo, request, source["order"], owner.baseline, stage=stage, mode=mode) == (bill, True)
    assert _files(workspace) == partial_files
    final, reused = close_multi_training_retry_failure(repo, tmp_path, workspace.name, error="owned preparation stopped", canceled=canceled)
    assert not reused and final["status"] == ("canceled" if canceled else "failed")
    assert final.get(FIELD) == original.get(FIELD) and final.get(supervision.SUCCESS) == original.get(supervision.SUCCESS)
    assert close_multi_training_retry_failure(repo, tmp_path, workspace.name, error="owned preparation stopped", canceled=canceled) == (final, True)
    closed_files = _files(workspace)
    report = supervision.inspect_multi_retry_preparation_failure(repo, request, source["order"], owner.baseline,
        stage=stage, mode=mode, _historical=True, _closed_status="canceled" if canceled else "failed")
    assert bill == {**report, "settlement_performed": True}
    if not canceled:
        parent = repo.get_run_with_order(workspace.name)
        next_run = child(parent, "continued-preparation")
        repo.reserve_retry(source=parent, initial_run=next_run)
        target = tmp_path / next_run["job_id"]
        _status(repo, target, next_run, "running")
        plan = plan_multi_tpe_retry(repo, tmp_path, workspace.name, target.name)
        assert plan["authority"]["checkpoint_source_run_id"] == "run"
        assert plan["authority"]["charged_seconds"] == bill["charged_seconds"]
        assert plan["prior_reserved_epochs"] == epochs and plan["planned_reserved_epochs"] == epochs + 1
        if (stage, mode) in (("verification", "committed_unconfirmed"), ("preparation", "failed")):
            # Execute the planned third generation, not merely its read-only proposal.
            order = source["order"]
            next_context = prepare_multi_tpe_order(order, target, target.name)["context"]
            next_request = NodeExecutionRequest(
                f"{target.name}:{next_context.stage_id}:{next_context.node_id}",
                next_context.envelope, next_context.runtime,
            )
            verifier = supervision.MultiTPERetryVerificationStopRecorder(repo, next_request, order)
            _execute(next_request, partial(_verify, crashed=False), verifier, bill["remaining_seconds"], None)
            entry, _ = supervision.seal_multi_retry_verification_success(repo, next_request, order, verifier.baseline)
            importer = supervision.MultiTPERetryPreparationStopRecorder(repo, next_request, order, stage="preparation")
            _execute(next_request, partial(_import, fault=None), importer, entry["report"]["remaining_seconds"], None)
            seal, _ = supervision.seal_multi_retry_import_success(repo, next_request, order, importer.baseline)
            assert seal["report"]["reserved_epochs"] == epochs + 1
            runner = training.MultiTPERetryStopRecorder(repo, next_request, order, repo.get_run(target.name)[FIELD])
            _execute(next_request, partial(_train, completed=False, failed=False), runner, runner.prepared["remaining_seconds"], None)
            result, reused = training.settle_multi_retry_supervision(repo, next_request, order, runner.prepared)
            assert not reused and result["phase"] == "trials_completed"
            assert result["reserved_epochs"] == epochs + 1
            assert result["charged_seconds"] > bill["charged_seconds"]
            assert 0 < result["remaining_seconds"] < bill["remaining_seconds"]
            assert not result["recovery_authorized"]
            assert training.settle_multi_retry_supervision(repo, next_request, order, runner.prepared) == (result, True)
            assert repo.get_run(target.name)["status"] == "running"  # Delivery is a separate proof.
        assert repo.get_run_with_order(workspace.name) == parent
    assert _files(workspace) == closed_files and _files(root) == source_files and repo.get_run_with_order("run") == source
