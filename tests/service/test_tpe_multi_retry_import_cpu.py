"""Actual vector checkpoint import under owned verification/import supervision."""

import os
from functools import partial

import pytest

from dsnnml.service import tpe_multi_root_dispatch as dispatch
from dsnnml.service import tpe_retry_preparation_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError, NodeExecutionRequest, NodeExecutionResult
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from dsnnml.service.tpe_failure_completion import close_multi_root_training_failure
from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order
from dsnnml.service.tpe_retry_preparation import prepare_multi_tpe_retry_dispatch
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_root_dispatch import _execute
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_retry_plan import _stop
from tests.service.test_tpe_multi_retry_registration import _status
from tests.service.test_tpe_multi_retry_verification_cpu import _verify
from tests.service.test_tpe_multi_root_dispatch import setup
from tests.service.test_tpe_retry_registration import child


def _import(context, *, fault):
    root = context.runtime.local_workspace().absolute()
    repo = ProductionOrderRepository(root.parent)
    source_id = repo.get_run(root.name)["source_job_id"]

    class Fault:
        def raise_if_requested(self, point):
            if context.cancellation_token is not None:
                context.cancellation_token.raise_if_requested(point)
            if point == "tpe_checkpoint_import_after_validation":
                if fault == "crash":
                    os._exit(85)  # Only this test's owned import process.
                if fault == "error":
                    raise OSError("owned failure after checkpoint copy")

    with pytest.MonkeyPatch.context() as patch:
        _forbid_writes(patch)
        result = prepare_multi_tpe_retry_dispatch(repo, root.parent, source_id, root.name, cancellation_token=Fault())
    return NodeExecutionResult(outputs=result)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("completed,fault", [(False, None), (True, None), (False, "error"), (False, "crash")])
def test_actual_vector_import_preserves_evidence_and_charges_owner_time(tmp_path, monkeypatch, completed, fault):
    repo, root = setup(tmp_path)
    monkeypatch.setattr(dispatch, "_search_worker", partial(_stop, completed=completed))
    with pytest.raises(NodeExecutionError):
        dispatch.execute_multi_root_delivery(repo, tmp_path, "run")
    close_multi_root_training_failure(repo, tmp_path, "run", error="owned checkpoint stop")
    source = repo.get_run_with_order("run")
    target = child(source, "import-cpu")
    repo.reserve_retry(source=source, initial_run=target)
    workspace = tmp_path / target["job_id"]
    _status(repo, workspace, target, "running")
    context = prepare_multi_tpe_order(source["order"], workspace, workspace.name)["context"]
    request = NodeExecutionRequest(f"{workspace.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    verification = supervision.MultiTPERetryVerificationStopRecorder(repo, request, source["order"])
    source_files = _files(root)
    _execute(request, partial(_verify, crashed=False), verification, 30., None)
    entry, _ = supervision.seal_multi_retry_verification_success(repo, request, source["order"], verification.baseline)
    owner = supervision.MultiTPERetryPreparationStopRecorder(repo, request, source["order"], stage="preparation")
    if fault:
        with pytest.raises(NodeExecutionError):
            _execute(request, partial(_import, fault=fault), owner, entry["report"]["remaining_seconds"], None)
    else:
        _execute(request, partial(_import, fault=None), owner, entry["report"]["remaining_seconds"], None)
    _forbid_writes(monkeypatch)
    prepared = repo.get_run(workspace.name)[FIELD]
    files = _files(workspace)
    if fault:
        assert prepared["phase"] == ("preparing" if fault == "crash" else "preparation_failed")
        if fault == "error":
            assert prepared["charged_seconds"] > entry["report"]["charged_seconds"]
            assert prepared["remaining_seconds"] < entry["report"]["remaining_seconds"]
        assert any("checkpoints" in path for path in files)
        with pytest.raises(ValueError):
            supervision.seal_multi_retry_import_success(repo, request, source["order"], owner.baseline)
        assert "preparation" not in repo.get_run(workspace.name)[supervision.SUCCESS]
    else:
        assert prepared["phase"] == "prepared" and len(prepared["imports"]) == 1
        assert prepared["reserved_epochs"] == (2 if completed else 3)
        assert prepared["inherited_journal"]["sha256"] == entry["result"]["plan"]["authority"]["journal_sha256"]
        report = supervision.inspect_multi_retry_import_cost(repo, request, source["order"], owner.baseline)
        assert report["charged_seconds"] == entry["report"]["charged_seconds"] + report["supervised_seconds"]
        assert 0 < report["remaining_seconds"] <= prepared["remaining_seconds"]
        seal, reused = supervision.seal_multi_retry_import_success(repo, request, source["order"], owner.baseline)
        assert not reused and not seal["dispatch_authorized"] and not report["recovery_authorized"]
        assert supervision.seal_multi_retry_import_success(repo, request, source["order"], owner.baseline) == (seal, True)
    with pytest.raises(OrderConflictError):
        prepare_multi_tpe_retry_dispatch(repo, tmp_path, "run", workspace.name)
    assert repo.get_run(workspace.name)[FIELD] == prepared and _files(workspace) == files
    assert repo.get_run_with_order("run") == source and _files(root) == source_files
