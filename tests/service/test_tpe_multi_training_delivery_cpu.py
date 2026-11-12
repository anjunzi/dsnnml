"""Real resumed vector training through export, publication and completed history."""

import os
from functools import partial

import pytest

from dsnnml.service import tpe_retry_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionResult
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from dsnnml.service.tpe_completion import complete_multi_tpe_run, load_completed_multi_tpe_run
from dsnnml.service.tpe_delivery_execution import execute_reserved_multi_tpe_delivery
from dsnnml.service.tpe_delivery_reservation import reserve_multi_tpe_delivery
from dsnnml.service.tpe_export_supervision import (
    MultiTPEExportStopRecorder,
    settle_multi_export_supervision,
)
from dsnnml.service.tpe_publication import (
    MultiTPEPublicationStopRecorder,
    publish_multi_tpe_delivery,
    settle_multi_publication_supervision,
)
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_root_dispatch import _execute
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_delivery_dispatch import _guard
from tests.service.test_tpe_multi_retry_execution_cpu import _train, prepared_retry


def _deliver(context, *, exporting):
    root = context.runtime.local_workspace().absolute()
    repo = ProductionOrderRepository(root.parent)
    if exporting:
        result = execute_reserved_multi_tpe_delivery(repo, root.parent, root.name, cancellation_token=context.cancellation_token)
        return NodeExecutionResult(outputs=result["terminal"])
    return publish_multi_tpe_delivery(repo, root.parent, root.name, cancellation_token=context.cancellation_token)


def _export(context):
    return _guard(partial(_deliver, exporting=True), context, export=True)


def _publish(context):
    return _guard(partial(_deliver, exporting=False), context)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
def test_actual_vector_training_retry_delivers_and_revalidates_completed_history(tmp_path, monkeypatch):
    repo, source, root, workspace, request, _ = prepared_retry(tmp_path, monkeypatch, False)
    order = source["order"]
    ancestor = _files(root)
    owner = supervision.MultiTPERetryStopRecorder(repo, request, order, repo.get_run(workspace.name)[FIELD])
    _execute(request, partial(_train, completed=False, failed=False), owner, owner.prepared["remaining_seconds"], None)
    _forbid_writes(monkeypatch)
    training, _ = supervision.settle_multi_retry_supervision(repo, request, order, owner.prepared)
    reserved = reserve_multi_tpe_delivery(repo, tmp_path, workspace.name)
    assert reserved["reserved_epochs"] == 3 and reserved["charged_seconds"] > training["charged_seconds"]
    exporter = MultiTPEExportStopRecorder(repo, request, order, reserved)
    _execute(request, _export, exporter, reserved["remaining_seconds"], None)
    exported, _ = settle_multi_export_supervision(repo, request, order)
    publisher = MultiTPEPublicationStopRecorder(repo, request, order, exported)
    _execute(request, _publish, publisher, exported["remaining_seconds"], None)
    published, _ = settle_multi_publication_supervision(repo, request, order)
    assert published["reserved_epochs"] == 3 and published["charged_seconds"] > exported["charged_seconds"]
    assert repo.get_run(workspace.name)["status"] == "running" and not published["run_success_authorized"]
    final, reused = complete_multi_tpe_run(repo, tmp_path, workspace.name)
    assert not reused and final["status"] == "succeeded"
    result = load_completed_multi_tpe_run(repo, tmp_path, workspace.name)
    assert result["run"] == final
    assert len(result["evidence"]["summary"]["hpo"]["selection_values"]) == 2
    assert complete_multi_tpe_run(repo, tmp_path, workspace.name) == (final, True)
    assert _files(root) == ancestor and repo.get_run_with_order("run") == source
    before = _files(workspace)
    with pytest.raises((ValueError, OrderConflictError)):
        reserve_multi_tpe_delivery(repo, tmp_path, workspace.name)
    assert _files(workspace) == before
    stop = root / "tpe-supervised-exit.json"
    stop.write_bytes(stop.read_bytes() + b" ")
    with pytest.raises(ValueError):
        load_completed_multi_tpe_run(repo, tmp_path, workspace.name)
    assert repo.get_run(workspace.name) == final
