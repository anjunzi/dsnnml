"""Recovery import cancellation preserves preparation without starting export."""

import os
import sqlite3

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_delivery_dispatch as dispatch
from dsnnml.service import tpe_stage_cancellation as stage
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_delivery_recovery_supervision import TPERecoveryExportStopRecorder
from dsnnml.service.tpe_order_contract import prepare_tpe_order
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_delivery_dispatch import _prepare, _source_and_retry, _verify
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_root_dispatch import _setup


@pytest.mark.parametrize("fault", ["status", "phase", "ledger", "bill", "ordinary", "owner", "snapshot", "exit", "start", "terminal"])
def test_unstarted_recovery_export_requires_sealed_import(tmp_path, fault):
    run = {"status": "running", "tpe_delivery_recovery": {"phase": "prepared"},
           "tpe_preparation_success": {"verification": {}, "preparation": {}}}
    stage.require_recovery_export_unstarted(tmp_path, run)
    if fault == "status":
        run["status"] = "failed"
    elif fault == "phase":
        run["tpe_delivery_recovery"]["phase"] = "executing"
    elif fault == "ledger":
        del run["tpe_preparation_success"]["preparation"]
    elif fault == "bill":
        run["tpe_recovery_export_settlement"] = {}
    elif fault == "ordinary":
        run["tpe_delivery_reservation"] = {}
    else:
        path = tmp_path / {"owner": "tpe-recovery-export-start.json", "snapshot": "tpe-recovery-export-prepared.json",
            "exit": "tpe-recovery-export-exit.json", "start": "tpe-delivery-recovery/execution-prepared.json",
            "terminal": "tpe-delivery-recovery/execution-terminal.json"}[fault]
        path.parent.mkdir(exist_ok=True)
        path.write_text("{}")
    with pytest.raises(ValueError):
        stage.require_recovery_export_unstarted(tmp_path, run)


def test_recovery_export_arm_holds_close_lock(tmp_path):
    repo, _ = _setup(tmp_path)
    owner = TPERecoveryExportStopRecorder.__new__(TPERecoveryExportStopRecorder)
    owner.repository = repo

    def locked():
        with sqlite3.connect(repo.db_path, timeout=0) as connection:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                connection.execute("BEGIN IMMEDIATE")

    owner._arm = locked
    owner.arm()


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
def test_real_recovery_import_cancel_closes_without_export(tmp_path, monkeypatch):
    repo, source_root, root = _source_and_retry(tmp_path, monkeypatch)
    source, source_files = repo.get_run_with_order(source_root.name), _files(source_root)
    token = CancellationToken()
    seal = dispatch.seal_delivery_preparation_success

    def stop_after_import(*args, **kwargs):
        result = seal(*args, **kwargs)
        if kwargs["stage"] == "preparation":
            token.request("stop after recovery checkpoint import")
        return result

    monkeypatch.setattr(dispatch, "seal_delivery_preparation_success", stop_after_import)
    monkeypatch.setattr(dispatch, "_verification_worker", _verify)
    monkeypatch.setattr(dispatch, "_preparation_worker", _prepare)
    with pytest.raises(CancellationRequested):
        dispatch.execute_delivery_retry(repo, tmp_path, root.name, cancellation_token=token)
    before = repo.get_run_with_order(root.name)
    prepared = before["run"]["tpe_delivery_recovery"]
    assert prepared["phase"] == "prepared" and "tpe_recovery_export_settlement" not in before["run"]
    context = prepare_tpe_order(before["order"], root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = TPERecoveryExportStopRecorder(repo, request, before["order"], prepared)
    reader = ReadOnlyRunRepository(repo.db_path)
    proof = stage.inspect_recovery_preexport_cancellation(reader, tmp_path, root.name)
    final, reused = stage.close_recovery_preexport_cancellation(repo, tmp_path, root.name, reason=token.reason)
    assert final["status"] == "canceled" and not reused
    assert {k: v for k, v in final.items() if k.startswith("tpe_")} == {
        k: v for k, v in before["run"].items() if k.startswith("tpe_")}
    closed = stage.inspect_closed_recovery_preexport_cancellation(reader, tmp_path, root.name)
    assert closed["bill_sha256"] == proof["bill_sha256"] and closed["charged_seconds"] == proof["charged_seconds"]
    files = _files(root)
    assert stage.close_recovery_preexport_cancellation(repo, tmp_path, root.name, reason=token.reason) == (final, True)
    with pytest.raises(ValueError):
        owner.arm()
    canceled = repo.get_run_with_order(root.name)
    with pytest.raises(ValueError):
        repo.reserve_retry(source=canceled, initial_run=child(canceled, "forbidden"))
    assert _files(root) == files and not list(root.rglob("*.onnx"))
    reservation = root / "tpe-delivery-recovery/reservation.json"
    reservation.write_bytes(reservation.read_bytes() + b"invalid")
    changed = _files(root)
    with pytest.raises(ValueError):
        stage.inspect_closed_recovery_preexport_cancellation(reader, tmp_path, root.name)
    assert repo.get_run(root.name) == final and _files(root) == changed
    assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files
