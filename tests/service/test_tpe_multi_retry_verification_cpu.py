"""Actual vector verification process ownership, evidence and cumulative bill."""

import os
from functools import partial

import pytest

from dsnnml.service import tpe_multi_root_dispatch as dispatch
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest, NodeExecutionResult
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.tpe_failure_completion import close_multi_root_training_failure
from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order
from dsnnml.service.tpe_retry_reservation import FIELD, reserve_multi_tpe_retry
from dsnnml.service.tpe_root_dispatch import _execute
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_retry_plan import _stop
from tests.service.test_tpe_multi_retry_registration import _status
from tests.service.test_tpe_multi_root_dispatch import setup
from tests.service.test_tpe_retry_registration import child


def _verify(context, *, crashed):
    root = context.runtime.local_workspace().absolute()
    repo = ProductionOrderRepository(root.parent)
    source_id = repo.get_run(root.name)["source_job_id"]
    with pytest.MonkeyPatch.context() as patch:
        _forbid_writes(patch)
        result = reserve_multi_tpe_retry(repo, root.parent, source_id, root.name,
                                        cancellation_token=context.cancellation_token)
    if crashed:
        os._exit(85)  # This test's owned child only, after committing its claim.
    return NodeExecutionResult(outputs=result)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("completed,crashed", [(False, False), (True, False), (False, True)])
def test_actual_vector_verification_uses_owned_upper_bound(tmp_path, monkeypatch, completed, crashed):
    repo, root = setup(tmp_path)
    monkeypatch.setattr(dispatch, "_search_worker", partial(_stop, completed=completed))
    with pytest.raises(NodeExecutionError):
        dispatch.execute_multi_root_delivery(repo, tmp_path, "run")
    close_multi_root_training_failure(repo, tmp_path, "run", error="owned checkpoint stop")
    source = repo.get_run_with_order("run")
    target = child(source, "verification-cpu")
    repo.reserve_retry(source=source, initial_run=target)
    workspace = tmp_path / target["job_id"]
    _status(repo, workspace, target, "running")
    context = prepare_multi_tpe_order(source["order"], workspace, workspace.name)["context"]
    request = NodeExecutionRequest(f"{workspace.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = supervision.MultiTPERetryVerificationStopRecorder(repo, request, source["order"])
    source_files = _files(root)
    if crashed:
        with pytest.raises(NodeExecutionError):
            _execute(request, partial(_verify, crashed=True), owner, 30., None)
    else:
        _execute(request, partial(_verify, crashed=False), owner, 30., None)
    _forbid_writes(monkeypatch)
    stopped = supervision.inspect_multi_retry_verification_stopped(request, source["order"], owner.baseline)
    assert stopped["exitcode"] == (85 if crashed else 0) and stopped["elapsed_seconds_upper_bound"] > 0
    reserved = repo.get_run(workspace.name)[FIELD]
    assert reserved["phase"] == "reserved"
    files = _files(workspace)
    if crashed:
        with pytest.raises(ValueError, match="normal worker exit"):
            supervision.seal_multi_retry_verification_success(repo, request, source["order"], owner.baseline)
        assert supervision.SUCCESS not in repo.get_run(workspace.name)
    else:
        entry, reused = supervision.seal_multi_retry_verification_success(repo, request, source["order"], owner.baseline)
        report = entry["report"]
        authority = reserved["plan"]["authority"]
        assert not reused and not entry["dispatch_authorized"] and not report["recovery_authorized"]
        assert report["charged_seconds"] == authority["charged_seconds"] + stopped["elapsed_seconds_upper_bound"]
        assert 0 < report["remaining_seconds"] <= reserved["remaining_seconds"]
        assert report["reserved_epochs"] == (2 if completed else 3)
        assert supervision.seal_multi_retry_verification_success(repo, request, source["order"], owner.baseline) == (entry, True)
        assert supervision.load_multi_retry_verification_budget(repo, request, source["order"], reserved) == report
    assert repo.get_run(workspace.name)[FIELD] == reserved and _files(workspace) == files
    assert repo.get_run_with_order("run") == source and _files(root) == source_files
    assert not (workspace / "tpe").exists()
