"""Cancel a sealed import without inventing a started training worker."""

import os
import sqlite3

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_stage_cancellation as stage
from dsnnml.service import tpe_training_dispatch as dispatch
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_order_contract import prepare_tpe_order
from dsnnml.service.tpe_retry_supervision import TPERetryStopRecorder
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_root_dispatch import _setup
from tests.service.test_tpe_training_dispatch import _source_and_retry


@pytest.mark.parametrize("fault", ["status", "phase", "ledger", "bill", "reservation", "owner", "start", "terminal"])
def test_unstarted_training_requires_exact_stage(tmp_path, fault):
    run = {"status": "running", "tpe_recovery_reservation": {"phase": "prepared"},
           "tpe_retry_preparation_success": {"verification": {}, "preparation": {}}}
    stage.require_training_unstarted(tmp_path, run)
    if fault == "status":
        run["status"] = "failed"
    elif fault == "phase":
        run["tpe_recovery_reservation"]["phase"] = "executing"
    elif fault == "ledger":
        del run["tpe_retry_preparation_success"]["preparation"]
    elif fault == "bill":
        run["tpe_supervised_settlement"] = {}
    elif fault == "reservation":
        run["tpe_delivery_reservation"] = {"phase": "reserved"}
    else:
        path = tmp_path / {"owner": "tpe-retry-supervision-start.json", "start": "tpe/retry-start.json",
                           "terminal": "tpe/retry-terminal.json"}[fault]
        path.parent.mkdir(exist_ok=True)
        path.write_text("{}")
    with pytest.raises(ValueError):
        stage.require_training_unstarted(tmp_path, run)


def test_training_owner_arm_holds_close_write_lock(tmp_path):
    repo, _ = _setup(tmp_path)
    owner = TPERetryStopRecorder.__new__(TPERetryStopRecorder)
    owner.repository = repo

    def check_locked():
        with sqlite3.connect(repo.db_path, timeout=0) as connection:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                connection.execute("BEGIN IMMEDIATE")

    owner._arm = check_locked
    owner.arm()


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
def test_real_import_to_training_cancel_reloads_actual_checkpoints(tmp_path, monkeypatch):
    repo, source_root, root = _source_and_retry(tmp_path)
    source, source_files = repo.get_run_with_order(source_root.name), _files(source_root)
    token = CancellationToken()
    seal = dispatch.seal_retry_import_success

    def stop_after_import(*args, **kwargs):
        result = seal(*args, **kwargs)
        token.request("stop after completed import")
        return result

    monkeypatch.setattr(dispatch, "seal_retry_import_success", stop_after_import)
    with pytest.raises(CancellationRequested):
        dispatch.execute_training_retry(repo, tmp_path, root.name, cancellation_token=token)
    before = repo.get_run_with_order(root.name)
    assert before["run"]["tpe_recovery_reservation"]["phase"] == "prepared"
    assert "tpe_supervised_settlement" not in before["run"]
    context = prepare_tpe_order(before["order"], root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = TPERetryStopRecorder(repo, request, before["order"], before["run"]["tpe_recovery_reservation"])
    reader = ReadOnlyRunRepository(repo.db_path)
    proof = stage.inspect_pretraining_cancellation(reader, tmp_path, root.name)
    final, reused = stage.close_pretraining_cancellation(repo, tmp_path, root.name, reason=token.reason)
    assert not reused and final["status"] == "canceled"
    assert {k: v for k, v in final.items() if k.startswith("tpe_")} == {
        k: v for k, v in before["run"].items() if k.startswith("tpe_")}
    closed = stage.inspect_closed_pretraining_cancellation(reader, tmp_path, root.name)
    assert closed["bill_sha256"] == proof["bill_sha256"] and closed["charged_seconds"] == proof["charged_seconds"]
    assert closed["previous_phase"] == "prepared" and not closed["next_stage_started"]
    files = _files(root)
    assert stage.close_pretraining_cancellation(repo, tmp_path, root.name, reason=token.reason) == (final, True)
    with pytest.raises(ValueError):
        owner.arm()
    canceled = repo.get_run_with_order(root.name)
    with pytest.raises(ValueError):
        repo.reserve_retry(source=canceled, initial_run=child(canceled, "forbidden"))
    assert _files(root) == files and not list(root.rglob("*.onnx"))
    revision = final["tpe_recovery_reservation"]["inherited_journal"]["revision"]
    journal = root / "tpe/journal" / f"{revision:04d}.json"
    journal.write_bytes(journal.read_bytes() + b" ")
    changed = _files(root)
    with pytest.raises(ValueError):
        stage.inspect_closed_pretraining_cancellation(reader, tmp_path, root.name)
    assert repo.get_run(root.name) == final and _files(root) == changed
    assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files
