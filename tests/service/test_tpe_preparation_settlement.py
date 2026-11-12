"""Control-plane ledger tests; mocked source proofs are not numerical acceptance."""

import copy
import json

import pytest

from dsnnml.service import tpe_delivery_recovery
from dsnnml.service.tpe_delivery_preparation_supervision import (
    SETTLEMENT,
    TPEDeliveryPreparationStopRecorder,
    inspect_closed_delivery_preparation,
    inspect_delivery_preparation_settlement,
    settle_delivery_preparation_supervision,
)
from dsnnml.service.tpe_delivery_recovery import FIELD
from tests.service.test_tpe_delivery_preparation_supervision import setup
from tests.service.test_tpe_supervision import simulated_stop


def prepared_failure(tmp_path, monkeypatch, stage, mode):
    repository, order, request, root = setup(tmp_path, "verification")
    evidence = {"charged_seconds": 10., "remaining_seconds": 110., "reserved_epochs": 2}
    monkeypatch.setattr(tpe_delivery_recovery, "inspect_delivery_recovery", lambda *a, **k: copy.deepcopy(evidence))
    child_id = request.runtime.run_id
    claim = {"version": "tpe-delivery-recovery-reservation-v1", "phase": "verifying",
             "source_run_id": "run", "child_run_id": child_id, "recovery_authorized": False}
    if stage == "preparation":
        ready = {**claim, "phase": "reserved", "evidence": evidence, "verification_elapsed_seconds": 2.,
                 "charged_seconds": 12., "remaining_seconds": 108., "reserved_epochs": 2}
        with repository._connect() as connection:
            repository._upsert_run(connection, {**repository.get_run(child_id), FIELD: ready})
        claim = {**ready, "phase": "preparing"}
    owner = TPEDeliveryPreparationStopRecorder(repository, request, order, stage=stage)
    owner.arm()
    if mode == "failed":
        claim = {**claim, "phase": stage + "_failed", stage + "_elapsed_seconds": 3., "error_type": "OSError"}
        if stage == "preparation":
            claim.update(charged_seconds=15., remaining_seconds=105., artifacts_may_exist=True)
    with repository._connect() as connection:
        repository._upsert_run(connection, {**repository.get_run(child_id), FIELD: claim})
    stopped = simulated_stop()
    stopped["elapsed_seconds"] = 5.
    stopped["tree"]["exitcode"] = 94
    owner.record(stopped)
    return repository, order, request, root, owner


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("mode", ["interrupted", "failed"])
def test_cost_replaces_observed_time_once_and_status_writers_cannot_forge(tmp_path, monkeypatch, stage, mode):
    repo, order, request, root, owner = prepared_failure(tmp_path, monkeypatch, stage, mode)
    run_id = request.runtime.run_id
    args = (repo, request, order, owner.baseline)
    options = {"stage": stage, "mode": mode}
    before = repo.get_run(run_id)
    files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    report = inspect_delivery_preparation_settlement(*args, **options)
    assert report["charged_seconds"] == (15. if stage == "verification" else 17.)
    assert report["remaining_seconds"] == 120. - report["charged_seconds"]
    assert report["reserved_epochs"] == 2 and report["stage_seconds_upper_bound"] == 5.
    assert report["stage_seconds_observed"] == (3. if mode == "failed" else None)
    assert not report["settlement_performed"] and not report["recovery_authorized"]
    assert not report["import_authorized"] and not report["run_success_authorized"]
    assert repo.get_run(run_id) == before
    repo.upsert_run({**before, SETTLEMENT: {"forged": True}})
    assert SETTLEMENT not in repo.get_run(run_id)
    saved, reused = settle_delivery_preparation_supervision(*args, **options)
    assert not reused and saved == {**report, "settlement_performed": True}
    assert settle_delivery_preparation_supervision(*args, **options) == (saved, True)
    repo.upsert_run({**before, SETTLEMENT: {"forged": True}})
    assert repo.get_run(run_id)[SETTLEMENT] == saved
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == files


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("fault", ["ancestor", "child", "mode", "clock", "claim", "receipt", "budget", "success", "baseline"])
def test_changed_or_inconsistent_state_cannot_be_settled(tmp_path, monkeypatch, stage, fault):
    repo, order, request, root, owner = prepared_failure(tmp_path, monkeypatch, stage, "failed")
    run_id = request.runtime.run_id
    mode = "failed"
    if fault in ("ancestor", "child"):
        changed_id = "run" if fault == "ancestor" else run_id
        repo.upsert_run({**repo.get_run(changed_id), "unexpected_change": True})
    elif fault == "mode":
        mode = "interrupted"
    elif fault == "receipt":
        (root / ("tpe-delivery-" + stage + "-exit.json")).write_text("{}")
    elif fault == "baseline":
        owner.baseline["authorities"][-2]["run"]["tpe_export_settlement"]["charged_seconds"] = 0.
    else:
        current = repo.get_run(run_id)
        altered = copy.deepcopy(current[FIELD])
        if fault == "clock":
            altered[stage + "_elapsed_seconds"] = 6.
        elif fault == "claim":
            altered["recovery_authorized"] = True
        elif fault == "success":
            altered["phase"] = "reserved" if stage == "verification" else "prepared"
        else:
            altered["charged_seconds"] = -1
        with repo._connect() as connection:
            repo._upsert_run(connection, {**current, FIELD: altered})
    before = repo.get_run(run_id)
    with pytest.raises(ValueError):
        settle_delivery_preparation_supervision(repo, request, order, owner.baseline, stage=stage, mode=mode)
    assert repo.get_run(run_id) == before and SETTLEMENT not in before


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("fault", ["cancel", "race", "write"])
def test_commit_safety_keeps_stage_unsettled(tmp_path, monkeypatch, stage, fault):
    repo, order, request, _, owner = prepared_failure(tmp_path, monkeypatch, stage, "interrupted")
    before = repo.get_run(request.runtime.run_id)

    class Token:
        def raise_if_requested(self, point):
            if point == "tpe_before_preparation_settlement":
                if fault == "cancel":
                    raise RuntimeError("cancel test")
                if fault == "race":
                    repo.upsert_run({**repo.get_run("run"), "changed_before_commit": True})

    if fault == "write":
        def fail(*args, **kwargs):
            raise OSError("simulated ledger write failure")
        monkeypatch.setattr(repo, "_upsert_run", fail)
    with pytest.raises((ValueError, RuntimeError, OSError)):
        settle_delivery_preparation_supervision(repo, request, order, owner.baseline,
            stage=stage, mode="interrupted", cancellation_token=Token())
    assert repo.get_run(request.runtime.run_id) == before


@pytest.mark.parametrize("stage", ["verification", "preparation"])
def test_exhausted_stage_cost_is_retained_without_authorization(tmp_path, monkeypatch, stage):
    repo, order, request, root, owner = prepared_failure(tmp_path, monkeypatch, stage, "interrupted")
    import json

    path = root / ("tpe-delivery-" + stage + "-exit.json")
    receipt = json.loads(path.read_text())
    receipt["stopped"]["elapsed_seconds"] = 150.
    path.write_text(json.dumps(receipt))  # Synthetic trusted-observer fixture, not process evidence.
    saved, _ = settle_delivery_preparation_supervision(repo, request, order, owner.baseline,
        stage=stage, mode="interrupted")
    assert saved["remaining_seconds"] == 0.
    assert saved["charged_seconds"] == (160. if stage == "verification" else 162.)
    assert not saved["recovery_authorized"]


@pytest.mark.parametrize("stage", ["verification", "preparation"])
def test_source_proof_changes_during_inspection_refused(tmp_path, monkeypatch, stage):
    repo, order, request, _, owner = prepared_failure(tmp_path, monkeypatch, stage, "interrupted")
    original = tpe_delivery_recovery.inspect_delivery_recovery
    calls = []

    def changing(*args, **kwargs):
        value = original(*args, **kwargs)
        calls.append(True)
        if len(calls) > 1:
            value["charged_seconds"] += 1.
        return value

    monkeypatch.setattr(tpe_delivery_recovery, "inspect_delivery_recovery", changing)
    with pytest.raises(ValueError, match="evidence changed"):
        settle_delivery_preparation_supervision(repo, request, order, owner.baseline,
            stage=stage, mode="interrupted")
    assert SETTLEMENT not in repo.get_run(request.runtime.run_id)


def closed_failure(tmp_path, monkeypatch, stage, mode):
    repo, order, request, root, owner = prepared_failure(tmp_path, monkeypatch, stage, mode)
    bill, _ = settle_delivery_preparation_supervision(repo, request, order, owner.baseline, stage=stage, mode=mode)
    closed = {**repo.get_run(request.runtime.run_id), "status": "failed",
              "finished_at": "2026-10-12T10:00:00+08:00", "error": "simulated supervised failure"}
    repo.upsert_run(closed)
    (root / "status.json").write_text(json.dumps(closed))
    return repo, order, request, root, owner, bill


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("mode", ["interrupted", "failed"])
def test_closed_failure_reloads_bill_without_settling_or_authorizing(tmp_path, monkeypatch, stage, mode):
    repo, order, request, root, owner, bill = closed_failure(tmp_path, monkeypatch, stage, mode)
    before = repo.get_run(request.runtime.run_id)
    files = {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}
    original = tpe_delivery_recovery.inspect_delivery_recovery
    calls = []

    def inspect(*args, **kwargs):
        calls.append(kwargs.get("_historical"))
        return original(*args, **kwargs)

    monkeypatch.setattr(tpe_delivery_recovery, "inspect_delivery_recovery", inspect)
    assert inspect_closed_delivery_preparation(repo, request, order) == bill
    assert calls == [True, True]
    with pytest.raises(ValueError):
        settle_delivery_preparation_supervision(repo, request, order, owner.baseline, stage=stage, mode=mode)
    assert repo.get_run(request.runtime.run_id) == before
    assert {p: p.read_bytes() for p in root.rglob("*") if p.is_file()} == files
    assert not bill["recovery_authorized"] and not bill["import_authorized"]


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("fault", ["missing_bill", "bill", "lifecycle", "extra_field", "replica", "missing_exit", "baseline", "running"])
def test_closed_failure_rejects_changed_pins_and_lifecycle(tmp_path, monkeypatch, stage, fault):
    repo, order, request, root, _, _ = closed_failure(tmp_path, monkeypatch, stage, "failed")
    current = repo.get_run(request.runtime.run_id)
    if fault == "missing_bill":
        current.pop(SETTLEMENT)
    elif fault == "bill":
        current[SETTLEMENT]["charged_seconds"] = 0.
    elif fault == "lifecycle":
        current["finished_at"] = ""
    elif fault == "extra_field":
        current["unrelated_change"] = True
    elif fault == "running":
        current["status"] = "running"
    elif fault == "replica":
        replica = {**current, "error": "different closure error"}
        (root / "status.json").write_text(json.dumps(replica))
    elif fault == "missing_exit":
        (root / ("tpe-delivery-" + stage + "-exit.json")).unlink()
    elif fault == "baseline":
        (root / ("tpe-delivery-" + stage + "-baseline.json")).write_text("{}")
    with repo._connect() as connection:
        repo._upsert_run(connection, current)
    with pytest.raises((ValueError, OSError)):
        inspect_closed_delivery_preparation(repo, request, order)
    assert repo.get_run(request.runtime.run_id) == current


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("fault", ["disk_race", "repository_race", "cancel"])
def test_closed_failure_does_not_return_stale_lifecycle(tmp_path, monkeypatch, stage, fault):
    repo, order, request, root, _, bill = closed_failure(tmp_path, monkeypatch, stage, "interrupted")
    original = tpe_delivery_recovery.inspect_delivery_recovery
    calls = []

    def changing(*args, **kwargs):
        calls.append(True)
        if len(calls) == 1:
            changed = {**repo.get_run(request.runtime.run_id), "error": "concurrent closure update"}
            if fault == "disk_race":
                (root / "status.json").write_text(json.dumps(changed))
            elif fault == "repository_race":
                repo.upsert_run(changed)
        return original(*args, **kwargs)

    class Token:
        def raise_if_requested(self, point):
            if fault == "cancel":
                raise RuntimeError("canceled historical inspection")

    monkeypatch.setattr(tpe_delivery_recovery, "inspect_delivery_recovery", changing)
    with pytest.raises((ValueError, RuntimeError)):
        inspect_closed_delivery_preparation(repo, request, order, cancellation_token=Token())
    assert repo.get_run(request.runtime.run_id)[SETTLEMENT] == bill


@pytest.mark.parametrize("stage", ["verification", "preparation"])
@pytest.mark.parametrize("fault", [None, "exit", "timeout", "clock", "phase", "import_changed", "stop_changed", "exhausted"])
def test_success_observation_is_read_only_not_a_failure_bill(tmp_path, monkeypatch, stage, fault):
    repo, order, request, root, owner = prepared_failure(tmp_path, monkeypatch, stage, "interrupted")
    current = repo.get_run(request.runtime.run_id)
    ready = current[FIELD]
    if stage == "verification":
        evidence = tpe_delivery_recovery.inspect_delivery_recovery()
        complete = {**ready, "phase": "reserved", "evidence": evidence, "verification_elapsed_seconds": 3.,
                    "charged_seconds": 13., "remaining_seconds": 107., "reserved_epochs": 2}
    else:
        complete = {**ready, "phase": "prepared", "preparation_elapsed_seconds": 3.,
                    "charged_seconds": 15., "remaining_seconds": 105., "imported_checkpoint": {"synthetic": True}}
    if fault == "clock":
        complete[stage + "_elapsed_seconds"] = 6.
    elif fault == "phase":
        complete["phase"] = "executing"
    with repo._connect() as connection:
        repo._upsert_run(connection, {**current, FIELD: complete})
    stop_path = root / ("tpe-delivery-" + stage + "-exit.json")
    receipt = json.loads(stop_path.read_text())
    receipt["stopped"]["tree"]["exitcode"] = 95 if fault == "exit" else 0
    receipt["stopped"]["timed_out"] = fault == "timeout"
    if fault == "exhausted":
        receipt["stopped"]["elapsed_seconds"] = 150.
    stop_path.write_text(json.dumps(receipt))  # Callback schema fixture, not real ownership evidence.
    calls = []

    def load(*args, **kwargs):
        calls.append(True)
        if fault == "import_changed" and len(calls) > 1:
            raise ValueError("synthetic changed imported checkpoint")
        if fault == "stop_changed" and len(calls) > 1:
            receipt["stopped"]["elapsed_seconds"] += 1.
            stop_path.write_text(json.dumps(receipt))
        if complete["phase"] != "prepared":
            raise ValueError("preparation is not committed")
        return copy.deepcopy(complete)

    monkeypatch.setattr(tpe_delivery_recovery, "load_prepared_delivery_recovery", load)
    before = repo.get_run(request.runtime.run_id)
    args = (repo, request, order, owner.baseline)
    invalid = fault in ("exit", "timeout", "clock", "phase") or (
        stage == "preparation" and fault in ("import_changed", "stop_changed"))
    if invalid:
        with pytest.raises(ValueError):
            inspect_delivery_preparation_settlement(*args, stage=stage, mode="complete")
    else:
        report = inspect_delivery_preparation_settlement(*args, stage=stage, mode="complete")
        assert report["phase"] == "complete" and report["stage_seconds_observed"] == 3.
        assert report["charged_seconds"] == (10. if stage == "verification" else 12.) + (150. if fault == "exhausted" else 5.)
        assert report["remaining_seconds"] == max(0., 120. - report["charged_seconds"])
        assert not report["settlement_performed"] and not report["recovery_authorized"]
        if stage == "preparation":
            assert len(calls) == 2
    with pytest.raises(ValueError, match="failure ledger"):
        settle_delivery_preparation_supervision(*args, stage=stage, mode="complete")
    assert repo.get_run(request.runtime.run_id) == before and SETTLEMENT not in before
