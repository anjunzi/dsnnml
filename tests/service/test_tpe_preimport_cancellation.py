"""Cancel sealed verification without inventing an imported checkpoint."""

import os
import sqlite3

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_stage_cancellation as stage
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_delivery_preparation_supervision import TPEDeliveryPreparationStopRecorder
from dsnnml.service.tpe_order_contract import prepare_tpe_order
from dsnnml.service.tpe_retry_preparation_supervision import TPERetryPreparationStopRecorder
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_root_dispatch import _setup


@pytest.mark.parametrize("kind", ["training", "recovery"])
@pytest.mark.parametrize("fault", ["phase", "ledger", "both", "later", "directory", "baseline", "start", "exit"])
def test_preimport_cancellation_rejects_consumed_or_ambiguous_stage(tmp_path, kind, fault):
    field = "tpe_recovery_reservation" if kind == "training" else "tpe_delivery_recovery"
    ledger = "tpe_retry_preparation_success" if kind == "training" else "tpe_preparation_success"
    run = {"status": "running", field: {"phase": "reserved"}, ledger: {"verification": {}}}
    stage.require_import_unstarted(tmp_path, run)
    if fault == "phase":
        run[field]["phase"] = "preparing"
    elif fault == "ledger":
        run[ledger]["preparation"] = {}
    elif fault == "both":
        run["tpe_delivery_recovery" if kind == "training" else "tpe_recovery_reservation"] = {}
    elif fault == "later":
        run["tpe_supervised_settlement"] = {}
    elif fault == "directory":
        (tmp_path / ("tpe" if kind == "training" else "tpe-delivery-recovery")).mkdir()
    else:
        prefix = "retry" if kind == "training" else "delivery"
        (tmp_path / f"tpe-{prefix}-preparation-{fault}.json").write_text("{}")
    with pytest.raises(ValueError):
        stage.require_import_unstarted(tmp_path, run)


@pytest.mark.parametrize("cls", [TPERetryPreparationStopRecorder, TPEDeliveryPreparationStopRecorder])
def test_preparation_arm_holds_close_lock(tmp_path, cls):
    repo, _ = _setup(tmp_path)
    owner = cls.__new__(cls)
    owner.repository = repo

    def locked():
        with sqlite3.connect(repo.db_path, timeout=0) as connection:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                connection.execute("BEGIN IMMEDIATE")

    owner._arm = locked
    owner.arm()


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("kind", ["training", "recovery"])
def test_real_verification_to_import_cancellation(tmp_path, monkeypatch, kind):
    if kind == "training":
        from dsnnml.service import tpe_training_dispatch as dispatch
        from tests.service.test_tpe_training_dispatch import _source_and_retry

        repo, source_root, root = _source_and_retry(tmp_path)
        execute, seal_name, cls = dispatch.execute_training_retry, "seal_retry_verification_success", TPERetryPreparationStopRecorder
        field, prefix = "tpe_recovery_reservation", "retry"
    else:
        from dsnnml.service import tpe_delivery_dispatch as dispatch
        from tests.service.test_tpe_delivery_dispatch import _source_and_retry

        repo, source_root, root = _source_and_retry(tmp_path, monkeypatch)
        execute, seal_name, cls = dispatch.execute_delivery_retry, "seal_delivery_preparation_success", TPEDeliveryPreparationStopRecorder
        field, prefix = "tpe_delivery_recovery", "delivery"
    source, source_files = repo.get_run_with_order(source_root.name), _files(source_root)
    token = CancellationToken()
    seal = getattr(dispatch, seal_name)

    def stop_after_verification(*args, **kwargs):
        result = seal(*args, **kwargs)
        token.request("stop before checkpoint import")
        return result

    monkeypatch.setattr(dispatch, seal_name, stop_after_verification)
    with pytest.raises(CancellationRequested):
        execute(repo, tmp_path, root.name, cancellation_token=token)
    before = repo.get_run_with_order(root.name)
    assert before["run"][field]["phase"] == "reserved"
    context = prepare_tpe_order(before["order"], root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = cls(repo, request, before["order"], stage="preparation")
    reader = ReadOnlyRunRepository(repo.db_path)
    proof = stage.inspect_preimport_cancellation(reader, tmp_path, root.name)
    final, reused = stage.close_preimport_cancellation(repo, tmp_path, root.name, reason=token.reason)
    assert not reused and final["status"] == "canceled"
    assert {k: v for k, v in final.items() if k.startswith("tpe_")} == {
        k: v for k, v in before["run"].items() if k.startswith("tpe_")}
    closed = stage.inspect_closed_preimport_cancellation(reader, tmp_path, root.name)
    assert closed["bill_sha256"] == proof["bill_sha256"] and closed["charged_seconds"] == proof["charged_seconds"]
    assert closed["previous_phase"] == "reserved" and not closed["next_stage_started"]
    files = _files(root)
    assert stage.close_preimport_cancellation(repo, tmp_path, root.name, reason=token.reason) == (final, True)
    with pytest.raises(ValueError):
        owner.arm()
    canceled = repo.get_run_with_order(root.name)
    with pytest.raises(ValueError):
        repo.reserve_retry(source=canceled, initial_run=child(canceled, "forbidden"))
    assert _files(root) == files and not (root / "tpe").exists() and not (root / "tpe-delivery-recovery").exists()
    intent = root / f"tpe-{prefix}-verification-start.json"
    intent.write_bytes(intent.read_bytes() + b"invalid")
    changed = _files(root)
    with pytest.raises(ValueError):
        stage.inspect_closed_preimport_cancellation(reader, tmp_path, root.name)
    assert repo.get_run(root.name) == final and _files(root) == changed
    assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files
