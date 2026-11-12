"""Cancellation before export preserves completed training and reservation cost."""

import copy
import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_stage_cancellation as stage
from dsnnml.service.order_repository import ReadOnlyRunRepository
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_root_dispatch import _setup


@pytest.mark.parametrize("fault", [None, "cost", "epochs", "elapsed", "selection", "source", "extra"])
def test_reserved_budget_is_recomputed_not_refunded(tmp_path, monkeypatch, fault):
    from dsnnml.service import tpe_delivery_reservation, tpe_selection

    root = tmp_path / "run"
    evidence = {"phase": "trials_completed", "charged_seconds": 10., "remaining_seconds": 110.,
                "reserved_epochs": 2, "journal_sha256": "journal"}
    selected = {"selected_trial": 1, "verification_elapsed_seconds": 1.}
    spec = {"context": None, "spec": None, "timeout_seconds": 120., "max_reserved_epochs": 2}
    monkeypatch.setattr(tpe_delivery_reservation, "_delivery_source", lambda *a, **k: (spec, evidence))
    monkeypatch.setattr(tpe_selection, "inspect_tpe_selection", lambda *a, **k: {**selected, "verification_elapsed_seconds": 5.})
    reserved = {"version": "tpe-delivery-reservation-v1", "phase": "reserved", "run_id": "run",
                "delivery_authorized": False, "source": copy.deepcopy(evidence), "selection": selected,
                "verification_elapsed_seconds": 3., "charged_seconds": 13., "remaining_seconds": 107., "reserved_epochs": 2}
    if fault == "cost":
        reserved["charged_seconds"] = 10.
    elif fault == "epochs":
        reserved["reserved_epochs"] = 0
    elif fault == "elapsed":
        reserved["verification_elapsed_seconds"] = -1.
    elif fault == "selection":
        reserved["selection"] = {"selected_trial": 2}
    elif fault == "source":
        reserved["source"]["journal_sha256"] = "changed"
    elif fault == "extra":
        reserved["extra"] = True
    if fault:
        with pytest.raises(ValueError):
            stage._preexport_bill(None, root, {"tpe_delivery_reservation": reserved}, None)
    else:
        assert stage._preexport_bill(None, root, {}, None) == evidence
        assert stage._preexport_bill(None, root, {"tpe_delivery_reservation": reserved}, None) == reserved


@pytest.mark.parametrize("name", ["tpe-delivery", "tpe-export-reserved.json", "tpe-export-supervision-start.json",
                                  "tpe-export-supervised-exit.json", "tpe-publication-supervision-start.json"])
def test_any_export_or_publication_intent_fences_cancel(tmp_path, name):
    (tmp_path / name).write_text("{}")
    with pytest.raises(ValueError, match="unstarted"):
        stage.require_export_unstarted(tmp_path, {})


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("kind", ["root", "training"])
@pytest.mark.parametrize("reserved", [False, True])
def test_real_training_to_export_gap_closes_without_refund(tmp_path, monkeypatch, kind, reserved):
    if kind == "training":
        from dsnnml.service import tpe_training_dispatch as dispatch
        from tests.service.test_tpe_training_dispatch import _source_and_retry

        repo, source_root, root = _source_and_retry(tmp_path)
        source, source_files = repo.get_run_with_order(source_root.name), _files(source_root)
        execute = dispatch.execute_training_retry_delivery
    else:
        from dsnnml.service import tpe_root_dispatch as dispatch

        repo, root = _setup(tmp_path)
        execute = dispatch.execute_root_delivery
    token = CancellationToken()
    reserve = dispatch.reserve_tpe_delivery

    def stop(*args, **kwargs):
        if reserved:
            result = reserve(*args, **kwargs)
            token.request("stop after selection reservation")
            return result
        token.request("stop before selection reservation")
        return reserve(*args, **kwargs)

    monkeypatch.setattr(dispatch, "reserve_tpe_delivery", stop)
    with pytest.raises(CancellationRequested):
        execute(repo, tmp_path, root.name, cancellation_token=token)
    run = repo.get_run(root.name)
    assert ("tpe_delivery_reservation" in run) == reserved
    if reserved:
        assert run["tpe_delivery_reservation"]["phase"] == "reserved"
    reader = ReadOnlyRunRepository(repo.db_path)
    proof = stage.inspect_preexport_cancellation(reader, tmp_path, root.name)
    final, reused = stage.close_preexport_cancellation(repo, tmp_path, root.name, reason=token.reason)
    assert final["status"] == "canceled" and not reused
    assert {k: v for k, v in final.items() if k.startswith("tpe_")} == {k: v for k, v in run.items() if k.startswith("tpe_")}
    closed = stage.inspect_closed_preexport_cancellation(reader, tmp_path, root.name)
    assert closed["bill_sha256"] == proof["bill_sha256"] and closed["charged_seconds"] == proof["charged_seconds"]
    assert closed["previous_phase"] == ("reserved" if reserved else "trials_completed")
    files = _files(root)
    assert stage.close_preexport_cancellation(repo, tmp_path, root.name, reason=token.reason) == (final, True)
    canceled = repo.get_run_with_order(root.name)
    with pytest.raises(ValueError):
        repo.reserve_retry(source=canceled, initial_run=child(canceled, "forbidden"))
    assert _files(root) == files and not (root / "tpe-delivery").exists()
    if kind == "training":
        assert repo.get_run_with_order(source_root.name) == source and _files(source_root) == source_files


@pytest.mark.parametrize("first", ["arm", "close", "late_intent"])
def test_export_start_and_close_serialize(tmp_path, monkeypatch, first):
    import sqlite3

    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_export_supervision import TPEExportStopRecorder
    from dsnnml.service.tpe_order_contract import prepare_tpe_order

    repo, root = _setup(tmp_path)
    reserved = {"phase": "reserved", "run_id": root.name, "delivery_authorized": False,
                "charged_seconds": 13., "remaining_seconds": 107., "reserved_epochs": 2}
    with repo._connect() as connection:
        repo._upsert_run(connection, {**repo.get_run(root.name), "tpe_delivery_reservation": reserved})
    monkeypatch.setattr(stage, "_preexport_bill", lambda *a, **k: reserved)
    order = repo.get_run_with_order(root.name)["order"]
    context = prepare_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = TPEExportStopRecorder(repo, request, order, reserved)
    arm = owner._arm

    def locked():
        with sqlite3.connect(repo.db_path, timeout=0) as connection:
            with pytest.raises(sqlite3.OperationalError, match="locked"):
                connection.execute("BEGIN IMMEDIATE")
        return arm()

    monkeypatch.setattr(owner, "_arm", locked)
    if first == "close":
        final, _ = stage.close_preexport_cancellation(repo, tmp_path, root.name, reason="stop")
        files = _files(root)
        with pytest.raises(ValueError):
            owner.arm()
        assert repo.get_run(root.name) == final and _files(root) == files
    else:
        if first == "arm":
            owner.arm()
        else:
            original = repo._assert_authority

            def race(connection, observations):
                original(connection, observations)
                (root / "tpe-export-supervision-start.json").write_text("{}")

            monkeypatch.setattr(repo, "_assert_authority", race)
        before = repo.get_run(root.name)
        with pytest.raises(ValueError, match="unstarted"):
            stage.close_preexport_cancellation(repo, tmp_path, root.name, reason="stop")
        assert repo.get_run(root.name) == before
