"""Actual recovery controller stops and closure, retaining all ancestor evidence."""

import os
from dataclasses import replace
from functools import partial

import pytest

from dsnnml.service import tpe_multi_delivery_dispatch as dispatch
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_completion import complete_multi_tpe_run, load_completed_multi_tpe_run
from dsnnml.service.tpe_delivery_failure import inspect_multi_delivery_failure
from dsnnml.service.tpe_failure_completion import close_multi_delivery_failure
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_multi_delivery_dispatch import (
    _export,
    _guard,
    _prepare,
    _publish,
    _verify,
    source_and_retry,
)
from tests.service.test_tpe_multi_retry_registration import _status
from tests.service.test_tpe_retry_registration import child


def _stage_fault(context, *, stage, mode=None):
    import torch

    if stage in {"verification", "preparation"}:
        point = ("tpe_before_delivery_recovery_reservation_commit" if stage == "verification"
                 else "tpe_before_delivery_import_settlement")

        class Fault:
            def raise_if_requested(self, current):
                if context.cancellation_token is not None:
                    context.cancellation_token.raise_if_requested(current)
                if current == point:
                    if (mode or ("interrupted" if stage == "preparation" else "failed")) == "interrupted":
                        os._exit(95)  # This owned test child only; imported bytes remain.
                    raise OSError("owned verification fault")

        return _guard(getattr(dispatch, "_" + stage + "_worker"), replace(context, cancellation_token=Fault()))
    if stage == "export":
        def fail(*args, **kwargs):
            raise OSError("owned recovery export fault")
        torch.onnx.export = fail
        return _guard(dispatch._export_worker, context, export=True)
    root = context.runtime.local_workspace()
    (root / "onnx").mkdir()
    (root / "onnx/blackbox_step.onnx").write_bytes(b"existing test artifact")
    return _guard(dispatch._publication_worker, context)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned Job handles")
@pytest.mark.parametrize("stage,resume", [("verification", False), ("preparation", False),
                                         ("export", False), ("publication", False), ("preparation", True)])
def test_actual_recovery_stage_failure_closes_and_retains_budget(tmp_path, monkeypatch, stage, resume):
    repo, ancestor, root, source = source_and_retry(tmp_path, monkeypatch)
    originals = _files(ancestor)
    with monkeypatch.context() as patch:
        for name, worker in (("verification", _verify), ("preparation", _prepare), ("export", _export), ("publication", _publish)):
            patch.setattr(dispatch, "_" + name + "_worker", worker)
        patch.setattr(dispatch, "_" + stage + "_worker", partial(_stage_fault, stage=stage))
        with pytest.raises(NodeExecutionError) as raised:
            dispatch.execute_multi_delivery_retry(repo, tmp_path, root.name)
        assert not hasattr(raised.value, "tpe_settlement_error")
    run = repo.get_run(root.name)
    field = ("tpe_preparation_settlement" if stage in {"verification", "preparation"} else
             "tpe_recovery_export_settlement" if stage == "export" else "tpe_publication_settlement")
    bill = run[field]
    assert bill["settlement_performed"] and bill["phase"] == ("interrupted" if stage == "preparation" else "failed")
    assert bill["charged_seconds"] > source["run"]["tpe_export_settlement"]["charged_seconds"]
    assert bill["reserved_epochs"] == 2 and run["status"] == "running"
    if stage != "publication":
        assert "tpe_publication" not in run
    if stage in {"verification", "preparation"}:
        assert "tpe_recovery_export_settlement" not in run
    if stage == "preparation":
        assert list((root / "tpe-delivery-recovery").rglob("*.pt"))
    partial_files = _files(root / "tpe-delivery-recovery") if (root / "tpe-delivery-recovery").exists() else {}
    final, reused = close_multi_delivery_failure(repo, tmp_path, root.name, error="owned recovery fault")
    assert not reused and final["status"] == "failed" and final[field] == bill
    assert inspect_multi_delivery_failure(repo, tmp_path, root.name, closed=True)["charged_seconds"] == bill["charged_seconds"]
    snapshot = _files(root)
    assert close_multi_delivery_failure(repo, tmp_path, root.name, error="owned recovery fault") == (final, True)
    assert _files(root) == snapshot
    if partial_files:
        assert _files(root / "tpe-delivery-recovery") == partial_files
    if resume:
        parent = repo.get_run_with_order(root.name)
        proposal = child(parent, "next-generation")
        repo.reserve_retry(source=parent, initial_run=proposal)
        target = tmp_path / proposal["job_id"]
        _status(repo, target, proposal, "running")
        for name, worker in (("verification", _verify), ("preparation", _prepare), ("export", _export), ("publication", _publish)):
            monkeypatch.setattr(dispatch, "_" + name + "_worker", worker)
        dispatch.execute_multi_delivery_retry(repo, tmp_path, target.name)
        completed, _ = complete_multi_tpe_run(repo, tmp_path, target.name)
        assert completed["status"] == "succeeded" and completed["attempt"] == 3
        assert completed["tpe_finalization"]["charged_seconds"] >= bill["charged_seconds"]
        assert completed["tpe_finalization"]["reserved_epochs"] == 2
        assert load_completed_multi_tpe_run(repo, tmp_path, target.name)["run"] == completed
        assert _files(root) == snapshot and repo.get_run(root.name) == final
    assert _files(ancestor) == originals and repo.get_run_with_order("run") == source
