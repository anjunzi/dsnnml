"""Actual third-generation vector continuation and cumulative replay exhaustion."""

import os
from functools import partial

import pytest

from dsnnml.service import tpe_retry_preparation_supervision as preparation
from dsnnml.service import tpe_retry_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_failure_completion import close_multi_training_retry_failure
from dsnnml.service.tpe_order_contract import prepare_multi_tpe_order
from dsnnml.service.tpe_retry_plan import plan_multi_tpe_retry
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_root_dispatch import _execute
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_retry_execution_cpu import _train, prepared_retry
from tests.service.test_tpe_multi_retry_import_cpu import _import
from tests.service.test_tpe_multi_retry_incomplete_cpu import _incomplete
from tests.service.test_tpe_multi_retry_registration import _status
from tests.service.test_tpe_multi_retry_verification_cpu import _verify
from tests.service.test_tpe_retry_registration import child


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("limit", [3, 256])
def test_actual_third_generation_preserves_replay_budget_and_cannot_refund(tmp_path, monkeypatch, limit):
    repo, root_source, root, second, request, _ = prepared_retry(tmp_path, monkeypatch, False, max_reserved_epochs=limit)
    order = root_source["order"]
    owner = supervision.MultiTPERetryStopRecorder(repo, request, order, repo.get_run(second.name)[FIELD])
    _execute(request, partial(_incomplete, mode="preclaim"), owner, owner.prepared["remaining_seconds"], None)
    bill, _ = supervision.settle_multi_retry_supervision(repo, request, order, owner.prepared, preclaim=True)
    close_multi_training_retry_failure(repo, tmp_path, second.name, error="owned preclaim stop")
    parent = repo.get_run_with_order(second.name)
    third = child(parent, "third-execution")
    repo.reserve_retry(source=parent, initial_run=third)
    target = tmp_path / third["job_id"]
    _status(repo, target, third, "running")
    ancestors = _files(root), _files(second)
    if limit == 3:
        _forbid_writes(monkeypatch)
        before, files = repo.get_run(target.name), _files(target)
        with pytest.raises(TimeoutError, match="cumulative epoch budget"):
            plan_multi_tpe_retry(repo, tmp_path, second.name, target.name)
        assert repo.get_run(target.name) == before and _files(target) == files
    else:
        context = prepare_multi_tpe_order(order, target, target.name)["context"]
        third_request = NodeExecutionRequest(f"{target.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
        verification = preparation.MultiTPERetryVerificationStopRecorder(repo, third_request, order)
        _execute(third_request, partial(_verify, crashed=False), verification, bill["remaining_seconds"], None)
        entry, _ = preparation.seal_multi_retry_verification_success(repo, third_request, order, verification.baseline)
        importer = preparation.MultiTPERetryPreparationStopRecorder(repo, third_request, order, stage="preparation")
        _execute(third_request, partial(_import, fault=None), importer, entry["report"]["remaining_seconds"], None)
        seal, _ = preparation.seal_multi_retry_import_success(repo, third_request, order, importer.baseline)
        assert seal["report"]["reserved_epochs"] == 4
        owner = supervision.MultiTPERetryStopRecorder(repo, third_request, order, repo.get_run(target.name)[FIELD])
        _execute(third_request, partial(_train, completed=False, failed=False), owner, owner.prepared["remaining_seconds"], None)
        _forbid_writes(monkeypatch)
        final, reused = supervision.settle_multi_retry_supervision(repo, third_request, order, owner.prepared)
        assert not reused and final["phase"] == "trials_completed"
        assert final["reserved_epochs"] == 4 and final["charged_seconds"] > bill["charged_seconds"]
        assert 0 < final["remaining_seconds"] < bill["remaining_seconds"]
        assert supervision.settle_multi_retry_supervision(repo, third_request, order, owner.prepared) == (final, True)
        assert repo.get_run(target.name)["status"] == "running"  # No delivery or lifecycle success inferred.
        assert not final["recovery_authorized"]
    assert (_files(root), _files(second)) == ancestors
    assert repo.get_run_with_order("run") == root_source and repo.get_run_with_order(second.name) == parent
