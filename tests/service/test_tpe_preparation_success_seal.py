"""Protected success snapshots; synthetic numerics do not prove algorithm results."""

import copy
import hashlib
import json

import pytest

from dsnnml.service import tpe_delivery_recovery
from dsnnml.service.tpe_delivery_preparation_supervision import (
    SUCCESS,
    inspect_delivery_preparation_settlement,
    load_delivery_preparation_budget,
    load_delivery_verification_budget,
    seal_delivery_preparation_success,
)
from dsnnml.service.tpe_delivery_recovery import FIELD
from dsnnml.service.tpe_delivery_recovery_execution import execute_delivery_recovery
from tests.service.test_tpe_preparation_settlement import prepared_failure


def prepared_success(tmp_path, monkeypatch, stage):
    repo, order, request, root, owner = prepared_failure(tmp_path, monkeypatch, stage, "interrupted")
    run = repo.get_run(request.runtime.run_id)
    state = run[FIELD]
    if stage == "verification":
        complete = {**state, "phase": "reserved", "evidence": tpe_delivery_recovery.inspect_delivery_recovery(),
                    "verification_elapsed_seconds": 3., "charged_seconds": 13., "remaining_seconds": 107., "reserved_epochs": 2}
    else:
        complete = {**state, "phase": "prepared", "preparation_elapsed_seconds": 3.,
                    "charged_seconds": 15., "remaining_seconds": 105., "imported_checkpoint": {"synthetic": True}}
    with repo._connect() as connection:
        repo._upsert_run(connection, {**run, FIELD: complete})
    stop_path = root / ("tpe-delivery-" + stage + "-exit.json")
    receipt = json.loads(stop_path.read_text())
    receipt["stopped"]["tree"]["exitcode"] = 0
    stop_path.write_text(json.dumps(receipt))
    monkeypatch.setattr(tpe_delivery_recovery, "load_prepared_delivery_recovery", lambda *a, **k: copy.deepcopy(complete))
    return repo, order, request, root, owner


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("exhausted", [False, True])
def test_snapshot_is_protected_idempotent_and_fences_old_budget(tmp_path, monkeypatch, stage, exhausted):
    repo, order, request, root, owner = prepared_success(tmp_path, monkeypatch, stage)
    if exhausted:
        path = root / ("tpe-delivery-" + stage + "-exit.json")
        receipt = json.loads(path.read_text())
        receipt["stopped"]["elapsed_seconds"] = 150.
        path.write_text(json.dumps(receipt))
    run_id = request.runtime.run_id
    before = repo.get_run(run_id)
    files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    repo.upsert_run({**before, SUCCESS: {"forged": True}})
    assert repo.get_run(run_id) == before
    args = (repo, request, order, owner.baseline)
    entry, reused = seal_delivery_preparation_success(*args, stage=stage)
    assert not reused and entry["result"] == before[FIELD]
    assert entry["report"]["settlement_performed"] and not entry["dispatch_authorized"]
    assert entry["report"]["charged_seconds"] == (10. if stage == "verification" else 12.) + (150. if exhausted else 5.)
    if exhausted:
        assert entry["report"]["remaining_seconds"] == 0.
    assert seal_delivery_preparation_success(*args, stage=stage) == (entry, True)
    report = inspect_delivery_preparation_settlement(*args, stage=stage, mode="complete")
    assert entry["report"] == {**report, "settlement_performed": True}
    repo.upsert_run(before)
    repo.upsert_run({**before, SUCCESS: {"forged": True}})
    assert repo.get_run(run_id)[SUCCESS] == {stage: entry}
    with pytest.raises((ValueError, OSError)):
        execute_delivery_recovery(repo, root.parent, "run", run_id)
    if stage == "verification":
        assert load_delivery_verification_budget(repo, request, order, before[FIELD]) == entry["report"]
        if exhausted:
            with pytest.raises(ValueError, match="remaining budget"):
                tpe_delivery_recovery.prepare_delivery_recovery(repo, root.parent, "run", run_id)
    else:
        assert load_delivery_preparation_budget(repo, request, order, before[FIELD]) == entry["report"]
        if exhausted:
            from dsnnml.service.tpe_delivery_recovery_supervision import (
                TPERecoveryExportStopRecorder,
            )

            with pytest.raises(ValueError, match="remaining effective budget"):
                TPERecoveryExportStopRecorder(repo, request, order, before[FIELD]).arm()
        with pytest.raises(ValueError):
            tpe_delivery_recovery.prepare_delivery_recovery(repo, root.parent, "run", run_id)
    with pytest.raises(ValueError, match="effective-budget"):
        tpe_delivery_recovery._source_bill_field(repo.get_run(run_id))
    assert repo.get_run(run_id)[FIELD] == before[FIELD]
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == files


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("fault", ["cancel", "ancestor", "child", "write", "write_after", "ambiguous", "changed_result"])
def test_success_snapshot_cannot_bypass_authority_or_replace_evidence(tmp_path, monkeypatch, stage, fault):
    repo, order, request, _, owner = prepared_success(tmp_path, monkeypatch, stage)
    run_id = request.runtime.run_id
    before = repo.get_run(run_id)
    args = (repo, request, order, owner.baseline)
    if fault in ("ambiguous", "changed_result"):
        entry, _ = seal_delivery_preparation_success(*args, stage=stage)
        altered = {stage: entry}
        if fault == "ambiguous":
            altered["unknown"] = entry
        else:
            altered[stage]["result"]["remaining_seconds"] += 1.
        with repo._connect() as connection:
            repo._upsert_run(connection, {**repo.get_run(run_id), SUCCESS: altered})
        before = repo.get_run(run_id)
    elif fault in ("write", "write_after"):
        original = repo._upsert_run
        def fail(*args, **kwargs):
            if fault == "write_after":
                original(*args, **kwargs)
            raise OSError("injected transaction failure")
        monkeypatch.setattr(repo, "_upsert_run", fail)

    class Token:
        def raise_if_requested(self, point):
            if point == "tpe_before_preparation_success_seal":
                if fault == "cancel":
                    raise RuntimeError("cancel seal")
                if fault in ("ancestor", "child"):
                    target = "run" if fault == "ancestor" else run_id
                    repo.upsert_run({**repo.get_run(target), "changed_before_seal": True})

    with pytest.raises((ValueError, RuntimeError, OSError)):
        seal_delivery_preparation_success(*args, stage=stage, cancellation_token=Token())
    actual = repo.get_run(run_id)
    assert actual.get(SUCCESS) == before.get(SUCCESS)
    assert actual[FIELD] == before[FIELD]


@pytest.mark.parametrize("phase", ["preparing", "prepared", "preparation_failed"])
@pytest.mark.parametrize("fault", [None, "old_cost", "reservation", "result", "receipt"])
def test_frozen_verification_rechecks_successor_and_budget(tmp_path, monkeypatch, phase, fault):
    repo, order, request, root, owner = prepared_success(tmp_path, monkeypatch, "verification")
    entry, _ = seal_delivery_preparation_success(repo, request, order, owner.baseline, stage="verification")
    reserved = copy.deepcopy(entry["result"])
    run = repo.get_run(request.runtime.run_id)
    state = {**reserved, "phase": phase}
    if phase != "preparing":
        state.update(preparation_elapsed_seconds=2., charged_seconds=entry["report"]["charged_seconds"] + 2.,
                     remaining_seconds=entry["report"]["remaining_seconds"] - 2.)
    if fault == "old_cost":
        state["charged_seconds"] = -1.  # Also invalid for the open preparing claim.
    elif fault == "reservation":
        state["verification_elapsed_seconds"] += 1.
    elif fault == "result":
        run[SUCCESS]["verification"]["result"]["charged_seconds"] += 1.
    elif fault == "receipt":
        (root / "tpe-delivery-verification-exit.json").write_text("{}")
    with repo._connect() as connection:
        repo._upsert_run(connection, {**run, FIELD: state})
    before = repo.get_run(request.runtime.run_id)
    if fault:
        with pytest.raises(ValueError):
            load_delivery_verification_budget(repo, request, order, reserved)
    else:
        assert load_delivery_verification_budget(repo, request, order, reserved) == entry["report"]
    assert repo.get_run(request.runtime.run_id) == before


def test_import_cannot_downgrade_unsealed_verification_supervision(tmp_path, monkeypatch):
    repo, _, request, root, _ = prepared_success(tmp_path, monkeypatch, "verification")
    before = repo.get_run(request.runtime.run_id)

    def forbidden(*args, **kwargs):
        pytest.fail("unsealed supervision reached the import action")

    monkeypatch.setattr(tpe_delivery_recovery, "_effective_import_budget", forbidden)
    with pytest.raises(ValueError, match="verification supervision.*seal"):
        tpe_delivery_recovery.prepare_delivery_recovery(repo, root.parent, "run", request.runtime.run_id)
    assert repo.get_run(request.runtime.run_id) == before
    assert not (root / "tpe-delivery-recovery").exists()


@pytest.mark.parametrize("fault", ["unsealed", "ledger", "result", "receipt", "loaded_result", "late_receipt", "late_run"])
def test_preparation_budget_revalidates_seal_and_final_read(tmp_path, monkeypatch, fault):
    repo, order, request, root, owner = prepared_success(tmp_path, monkeypatch, "preparation")
    run_id = request.runtime.run_id
    prepared = copy.deepcopy(repo.get_run(run_id)[FIELD])
    if fault != "unsealed":
        seal_delivery_preparation_success(repo, request, order, owner.baseline, stage="preparation")
    run = repo.get_run(run_id)
    if fault in ("ledger", "result"):
        if fault == "ledger":
            run[SUCCESS]["preparation"]["report"]["charged_seconds"] -= 1.
        else:
            run[SUCCESS]["preparation"]["result"]["remaining_seconds"] += 1.
        with repo._connect() as connection:
            repo._upsert_run(connection, run)
    stop = root / "tpe-delivery-preparation-exit.json"
    if fault == "receipt":
        stop.write_text("{}")
    calls = []

    def reload(*args, **kwargs):
        calls.append(True)
        if fault == "loaded_result":
            return {**prepared, "remaining_seconds": 0.}
        # Two reads happen inside complete inspection; attack its final extra read.
        if len(calls) == 3:
            if fault == "late_receipt":
                stop.write_text("{}")
            elif fault == "late_run":
                repo.upsert_run({**repo.get_run(run_id), "changed_at_final_read": True})
        return copy.deepcopy(prepared)

    monkeypatch.setattr(tpe_delivery_recovery, "load_prepared_delivery_recovery", reload)
    with pytest.raises(ValueError):
        load_delivery_preparation_budget(repo, request, order, prepared)
    assert repo.get_run(run_id)[FIELD] == prepared
    if fault == "unsealed":
        assert not calls
        from dsnnml.service.tpe_delivery_recovery_supervision import TPERecoveryExportStopRecorder

        files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
        with pytest.raises(ValueError, match="preparation supervision.*seal"):
            TPERecoveryExportStopRecorder(repo, request, order, prepared).arm()
        with pytest.raises(ValueError, match="preparation supervision.*seal"):
            execute_delivery_recovery(repo, root.parent, "run", run_id)
        assert repo.get_run(run_id)[FIELD] == prepared
        assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == files
    if fault in ("late_receipt", "late_run"):
        assert len(calls) == 3


@pytest.mark.parametrize("phase", ["executing", "exported", "failed", "canceled"])
@pytest.mark.parametrize("fault", [None, "snapshot", "intent", "live", "outside_stage", "publication"])
def test_frozen_preparation_budget_survives_only_bound_export_states(tmp_path, monkeypatch, phase, fault):
    from dsnnml.service.tpe_delivery_recovery_supervision import TPERecoveryExportStopRecorder
    from dsnnml.service.tpe_journal import _bytes

    repo, order, request, root, owner = prepared_success(tmp_path, monkeypatch, "preparation")
    entry, _ = seal_delivery_preparation_success(repo, request, order, owner.baseline, stage="preparation")
    prepared = copy.deepcopy(entry["result"])
    TPERecoveryExportStopRecorder(repo, request, order, prepared).arm()
    run = repo.get_run(request.runtime.run_id)
    state = {**prepared, "phase": phase}
    if phase != "executing":
        terminal = {"version": "tpe-delivery-recovery-terminal-v1", "phase": phase,
                    "child_run_id": request.runtime.run_id, "source_run_id": prepared["source_run_id"],
                    "prepared_sha256": hashlib.sha256(_bytes(prepared)).hexdigest()}
        directory = root / "tpe-delivery-recovery"
        directory.mkdir()
        (directory / "execution-terminal.json").write_text(json.dumps(terminal))
        state.update(terminal)
    if fault == "snapshot":
        (root / "tpe-recovery-export-prepared.json").write_text(json.dumps({**prepared, "remaining_seconds": 1.}))
    elif fault == "intent":
        (root / "tpe-recovery-export-start.json").write_text("{}")
    elif fault == "live":
        state["charged_seconds"] = 0.
    elif fault == "outside_stage":
        run["unrelated_mutation"] = True
    elif fault == "publication":
        # These fields are not evidence of preparation or valid publication.
        # Reading the earlier budget must not certify this synthetic later state.
        run["tpe_publication"] = {"phase": "publishing"}
        run["tpe_publication_settlement"] = {"synthetic": True}
    with repo._connect() as connection:
        repo._upsert_run(connection, {**run, FIELD: state})
    # Model tensors are synthetic in this control-plane test. Real workers are
    # exercised separately; this does not validate the export terminal bill.
    def load_prior(*args, **kwargs):
        assert kwargs["_historical"] is True
        return copy.deepcopy(prepared)

    original_inspector = tpe_delivery_recovery.inspect_delivery_recovery

    def inspect_prior(*args, **kwargs):
        assert kwargs["_historical"] is True
        return original_inspector(*args, **kwargs)

    monkeypatch.setattr(tpe_delivery_recovery, "_load_prepared_delivery_recovery", load_prior)
    monkeypatch.setattr(tpe_delivery_recovery, "inspect_delivery_recovery", inspect_prior)
    before = repo.get_run(request.runtime.run_id)
    if fault and not (fault == "publication" and phase == "exported"):
        with pytest.raises(ValueError):
            load_delivery_preparation_budget(repo, request, order, prepared)
    else:
        assert load_delivery_preparation_budget(repo, request, order, prepared) == entry["report"]
    assert repo.get_run(request.runtime.run_id) == before


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("fault", [None, "metadata", "replica", "receipt", "ledger", "late_disk", "canceled", "canceled_import_started", "succeeded"])
def test_closed_success_budget_is_read_only_and_requires_lifecycle_proof(tmp_path, monkeypatch, stage, fault):
    repo, order, request, root, owner = prepared_success(tmp_path, monkeypatch, stage)
    entry, _ = seal_delivery_preparation_success(repo, request, order, owner.baseline, stage=stage)
    run_id = request.runtime.run_id
    closed = {**repo.get_run(run_id), "status": "failed", "finished_at": "2026-10-12T12:00:00+08:00", "error": "outer failure"}
    if fault == "metadata":
        closed["finished_at"] = ""
    elif fault in {"canceled", "canceled_import_started", "succeeded"}:
        closed["status"] = "succeeded" if fault == "succeeded" else "canceled"
    if fault == "succeeded":
        # Corruption injection: ordinary writers now reject unproved success.
        with pytest.raises(ValueError, match="owning completion"):
            repo.upsert_run(closed)
        with repo._connect() as connection:
            repo._upsert_run(connection, closed)
    else:
        repo.upsert_run(closed)
    status = root / "status.json"
    status.write_text(json.dumps(closed))
    if fault == "canceled_import_started":
        (root / "tpe-delivery-preparation-start.json").write_text("{}")
    if fault == "replica":
        status.write_text(json.dumps({**closed, "error": "different closure"}))
    elif fault == "receipt":
        (root / ("tpe-delivery-" + stage + "-exit.json")).write_text("{}")
    elif fault == "ledger":
        changed = copy.deepcopy(closed)
        changed[SUCCESS][stage]["report"]["charged_seconds"] -= 1.
        with repo._connect() as connection:
            repo._upsert_run(connection, changed)
    monkeypatch.setattr(tpe_delivery_recovery, "_load_prepared_delivery_recovery",
                        lambda *a, **k: copy.deepcopy(entry["result"]))
    original = tpe_delivery_recovery.inspect_delivery_recovery

    def inspect(*args, **kwargs):
        if fault == "late_disk":
            status.write_text(json.dumps({**closed, "error": "changed while reading"}))
        return original(*args, **kwargs)

    monkeypatch.setattr(tpe_delivery_recovery, "inspect_delivery_recovery", inspect)
    before = repo.get_run(run_id)
    reader = load_delivery_verification_budget if stage == "verification" else load_delivery_preparation_budget
    # A sealed verification can be observed after cancellation only while the
    # import is provably unstarted. Reading its bill never authorizes dispatch.
    if fault and not (fault == "canceled" and stage == "verification"):
        with pytest.raises(ValueError):
            reader(repo, request, order, entry["result"])
    else:
        files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
        assert reader(repo, request, order, entry["result"]) == entry["report"]
        assert entry["dispatch_authorized"] is False
        assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == files
    with pytest.raises(ValueError):
        seal_delivery_preparation_success(repo, request, order, owner.baseline, stage=stage)
    assert repo.get_run(run_id) == before
