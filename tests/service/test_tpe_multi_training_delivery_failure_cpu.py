"""Stopped export/publication after vector training retry; no repeated training."""

import os
from functools import partial

import pytest

from dsnnml.service import tpe_multi_delivery_dispatch as recovery_dispatch
from dsnnml.service import tpe_retry_supervision as supervision
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_completion import complete_multi_tpe_run, load_completed_multi_tpe_run
from dsnnml.service.tpe_delivery_failure import inspect_multi_delivery_failure
from dsnnml.service.tpe_delivery_recovery import inspect_multi_delivery_recovery
from dsnnml.service.tpe_delivery_reservation import reserve_multi_tpe_delivery
from dsnnml.service.tpe_export_supervision import (
    MultiTPEExportStopRecorder,
    settle_multi_export_supervision,
)
from dsnnml.service.tpe_failure_completion import close_multi_delivery_failure
from dsnnml.service.tpe_publication import (
    MultiTPEPublicationStopRecorder,
    settle_multi_publication_supervision,
)
from dsnnml.service.tpe_retry_reservation import FIELD
from dsnnml.service.tpe_root_dispatch import _execute
from tests.service.test_cnn_progress_inspection import _files, _forbid_writes
from tests.service.test_tpe_multi_delivery_dispatch import (
    _export as _retry_export,
)
from tests.service.test_tpe_multi_delivery_dispatch import (
    _prepare as _retry_prepare,
)
from tests.service.test_tpe_multi_delivery_dispatch import (
    _publish as _retry_publish,
)
from tests.service.test_tpe_multi_delivery_dispatch import (
    _verify as _retry_verify,
)
from tests.service.test_tpe_multi_retry_execution_cpu import _train, prepared_retry
from tests.service.test_tpe_multi_retry_registration import _status
from tests.service.test_tpe_multi_training_delivery_cpu import _export, _publish
from tests.service.test_tpe_retry_registration import child


def _fail_export(context):
    import torch
    def fail(*args, **kwargs):
        raise OSError("owned resumed vector ONNX failure")
    torch.onnx.export = fail
    return _export(context)


def _fail_publication(context):
    root = context.runtime.local_workspace()
    (root / "onnx").mkdir()
    (root / "onnx/blackbox_step.onnx").write_bytes(b"owned test collision")
    return _publish(context)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("stage", ["export", "publication"])
def test_actual_vector_training_delivery_failure_closes_and_recovers_without_training(tmp_path, monkeypatch, stage):
    repo, source, root, workspace, request, _ = prepared_retry(tmp_path, monkeypatch, False)
    order = source["order"]
    ancestor = _files(root)
    owner = supervision.MultiTPERetryStopRecorder(repo, request, order, repo.get_run(workspace.name)[FIELD])
    _execute(request, partial(_train, completed=False, failed=False), owner, owner.prepared["remaining_seconds"], None)
    _forbid_writes(monkeypatch)
    training, _ = supervision.settle_multi_retry_supervision(repo, request, order, owner.prepared)
    reserved = reserve_multi_tpe_delivery(repo, tmp_path, workspace.name)
    exporter = MultiTPEExportStopRecorder(repo, request, order, reserved)
    if stage == "export":
        with pytest.raises(NodeExecutionError):
            _execute(request, _fail_export, exporter, reserved["remaining_seconds"], None)
        bill, _ = settle_multi_export_supervision(repo, request, order)
    else:
        _execute(request, _export, exporter, reserved["remaining_seconds"], None)
        exported, _ = settle_multi_export_supervision(repo, request, order)
        publisher = MultiTPEPublicationStopRecorder(repo, request, order, exported)
        with pytest.raises(NodeExecutionError):
            _execute(request, _fail_publication, publisher, exported["remaining_seconds"], None)
        bill, _ = settle_multi_publication_supervision(repo, request, order, mode="failed")
    assert bill["phase"] == "failed" and bill["reserved_epochs"] == 3
    assert bill["charged_seconds"] > training["charged_seconds"]
    evidence = inspect_multi_delivery_failure(repo, tmp_path, workspace.name)
    assert evidence["stage"] == stage and evidence["charged_seconds"] == bill["charged_seconds"]
    final, reused = close_multi_delivery_failure(repo, tmp_path, workspace.name, error="owned stopped vector delivery")
    assert not reused and final["status"] == "failed"
    closed_files = _files(workspace)
    closed = inspect_multi_delivery_failure(repo, tmp_path, workspace.name, closed=True)
    assert closed["bill_sha256"] == evidence["bill_sha256"]
    assert close_multi_delivery_failure(repo, tmp_path, workspace.name, error="owned stopped vector delivery") == (final, True)
    assert _files(workspace) == closed_files
    parent = repo.get_run_with_order(workspace.name)
    proposal = child(parent, "only-delivery-plan")
    repo.reserve_retry(source=parent, initial_run=proposal)
    target = tmp_path / proposal["job_id"]
    _status(repo, target, proposal, "running")
    before = _files(tmp_path)
    plan = inspect_multi_delivery_recovery(repo, tmp_path, workspace.name, target.name)
    assert plan["charged_seconds"] == bill["charged_seconds"] and plan["reserved_epochs"] == 3
    assert not plan["recovery_authorized"]
    assert _files(tmp_path) == before and _files(workspace) == closed_files and _files(root) == ancestor
    assert repo.get_run_with_order("run") == source and repo.get_run_with_order(workspace.name) == parent
    for name, worker in (("verification", _retry_verify), ("preparation", _retry_prepare),
                         ("export", _retry_export), ("publication", _retry_publish)):
        monkeypatch.setattr(recovery_dispatch, "_" + name + "_worker", worker)
    delivered = recovery_dispatch.execute_multi_delivery_retry(repo, tmp_path, target.name)
    assert len(delivered.outputs["summary"]["hpo"]["selection_values"]) == 2
    publication = repo.get_run(target.name)["tpe_publication_settlement"]
    assert publication["reserved_epochs"] == 3 and publication["charged_seconds"] > bill["charged_seconds"]
    final, reused = complete_multi_tpe_run(repo, tmp_path, target.name)
    assert not reused and final["status"] == "succeeded"
    assert final["tpe_finalization"]["remaining_seconds"] > 0
    assert load_completed_multi_tpe_run(repo, tmp_path, target.name)["run"] == final
    assert complete_multi_tpe_run(repo, tmp_path, target.name) == (final, True)
    assert _files(workspace) == closed_files and _files(root) == ancestor
    assert repo.get_run_with_order("run") == source and repo.get_run_with_order(workspace.name) == parent
    before = _files(target)
    with pytest.raises(ValueError, match="relaunch|running"):
        recovery_dispatch.execute_multi_delivery_retry(repo, tmp_path, target.name)
    assert _files(target) == before
    stop = root / "tpe-supervised-exit.json"
    stop.write_bytes(stop.read_bytes() + b" ")
    with pytest.raises(ValueError):
        load_completed_multi_tpe_run(repo, tmp_path, target.name)
    assert repo.get_run(target.name) == final
