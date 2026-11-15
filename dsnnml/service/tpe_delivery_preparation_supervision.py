"""Owner-bound verification/import observations and failed-stage cost settlement.

Only the supervisor holding the real process/Job handles may call record.
Saved authority snapshots describe the start, not the validity of model evidence.
Settlement separately revalidates the source; neither operation authorizes retry.
"""

import copy
import hashlib
import os

from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _publish
from dsnnml.service.tpe_delivery_audit import audit_scope, reuse_multi_delivery_budget
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_delivery_recovery import FIELD, _source_bill_field
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import CONTRACT, MULTI_CONTRACT
from dsnnml.service.tpe_supervision import _binding, _validate_stop

SETTLEMENT = "tpe_preparation_settlement"
SUCCESS = "tpe_preparation_success"


def _closed_stage_status(root, record, *, status="failed"):
    """Validate an explicit closed replica, never infer a process stop from it."""
    run = record["run"]
    if (status not in {"failed", "canceled"} or run.get("status") != status
            or not isinstance(run.get("finished_at"), str) or not run["finished_at"].strip()
            or not isinstance(run.get("error"), str) or not run["error"].strip()):
        raise ValueError("closed preparation requires failed lifecycle metadata")
    raw = _read(root / "status.json")
    replica = _decode(raw)
    keys = ("job_id", "order_id", "status", "device", "source_job_id", "root_job_id", "attempt",
            "internal_execution_contract", "delivery_options", "finished_at", "error")
    if (not isinstance(replica, dict)
            or _bytes({k: replica.get(k) for k in keys}) != _bytes({k: run.get(k) for k in keys})):
        raise ValueError("closed preparation disk lifecycle differs from repository")
    return raw


def _frozen_closed_status(repository, root, record, cancellation_token=None, *, _multi=False):
    """Completed lifecycle is bound separately; never fabricate running state."""
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_frozen_lifecycle")
    if _multi and record["run"].get("status") == "failed":
        run = record["run"]
        phase = run.get(FIELD, {}).get("phase")
        if phase in {"reserved", "prepared"} and SETTLEMENT not in run:
            from dsnnml.service.tpe_stage_cancellation import (
                require_import_unstarted,
                require_recovery_export_unstarted,
            )

            (require_import_unstarted if phase == "reserved" else require_recovery_export_unstarted)(root, run)
            return _closed_stage_status(root, record)
    if record["run"].get("status") == "canceled":
        run = record["run"]
        current, bill = run.get(FIELD), run.get("tpe_recovery_export_settlement")
        preparation_bill = run.get(SETTLEMENT)
        if (isinstance(current, dict) and current.get("phase") == "preparation_failed"
                and current.get("error_type") == "CancellationRequested"
                and isinstance(preparation_bill, dict) and preparation_bill.get("phase") == "failed"
                and preparation_bill.get("stage") == "preparation"
                and preparation_bill.get("error_type") == "CancellationRequested"
                and preparation_bill.get("settlement_performed") is True
                and not any(key in run for key in ("tpe_recovery_export_settlement", "tpe_publication",
                                                   "tpe_publication_settlement", "tpe_completion"))):
            # This only observes the preceding verification; the caller must
            # separately revalidate the canceled import and its stopped bill.
            return _closed_stage_status(root, record, status="canceled")
        if isinstance(current, dict) and current.get("phase") == "reserved":
            from dsnnml.service.tpe_stage_cancellation import require_import_unstarted

            require_import_unstarted(root, run)
            return _closed_stage_status(root, record, status="canceled")
        if isinstance(current, dict) and current.get("phase") == "prepared":
            from dsnnml.service.tpe_stage_cancellation import require_recovery_export_unstarted

            require_recovery_export_unstarted(root, run)
            return _closed_stage_status(root, record, status="canceled")
        publication, publication_bill = run.get("tpe_publication"), run.get("tpe_publication_settlement")
        publication_canceled = (isinstance(publication, dict) and publication.get("phase") in {"canceled", "published"}
            and isinstance(publication_bill, dict) and publication_bill.get("phase") == publication["phase"]
            and publication_bill.get("settlement_performed") is True)
        before_publication = (isinstance(current, dict) and current.get("phase") == "exported"
            and not any(key in run for key in ("tpe_publication", "tpe_publication_settlement")))
        if before_publication:
            from dsnnml.service.tpe_stage_cancellation import require_publication_unstarted

            require_publication_unstarted(root, run)
        export_phase = "exported" if publication_canceled or before_publication else "canceled"
        if (not isinstance(current, dict) or current.get("phase") != export_phase
                or not isinstance(bill, dict) or bill.get("phase") != export_phase
                or bill.get("settlement_performed") is not True
                or SETTLEMENT in run or (not publication_canceled
                    and any(key in run for key in ("tpe_publication", "tpe_publication_settlement")))):
            raise ValueError("canceled preparation history requires its canceled recovery export bill")
        # The export inspector separately proves this bill and stopped terminal.
        return _closed_stage_status(root, record, status="canceled")
    if record["run"].get("status") != "succeeded":
        return _closed_stage_status(root, record)
    from dsnnml.service.tpe_completion import (
        inspect_completion_binding,
        inspect_multi_completion_binding,
    )

    entry = (inspect_multi_completion_binding if _multi else inspect_completion_binding)(repository, root.parent, record["run"]["job_id"],
                                       cancellation_token=cancellation_token)
    if repository.get_run_with_order(record["run"]["job_id"]) != record:
        raise ValueError("completed preparation authority changed")
    return _bytes(entry)


def _success_entry(report, result):
    return {"version": "tpe-preparation-success-v1", "result": copy.deepcopy(result),
            "result_sha256": hashlib.sha256(_bytes(result)).hexdigest(),
            "report": {**copy.deepcopy(report), "settlement_performed": True}, "dispatch_authorized": False}


def _verification_budget_snapshot(run, reserved):
    """Structural starting budget only; the owned action must revalidate its proof."""
    if SUCCESS not in run:
        return reserved
    ledger = run[SUCCESS]
    if not isinstance(ledger, dict) or not ledger or not set(ledger) <= {"verification", "preparation"}:
        raise ValueError("invalid supervised preparation ledger")
    if "verification" not in ledger:
        return reserved
    entry = ledger["verification"]
    report = entry.get("report") if isinstance(entry, dict) else None
    if (not isinstance(report, dict) or report.get("phase") != "complete" or report.get("stage") != "verification"
            or report.get("settlement_performed") is not True
            or not all(_seconds(report.get(k)) for k in ("charged_seconds", "remaining_seconds"))
            or type(report.get("reserved_epochs")) is not int or report["reserved_epochs"] != reserved.get("reserved_epochs")
            or _bytes(entry) != _bytes(_success_entry(report, reserved))):
        raise ValueError("supervised verification budget differs from its reserved snapshot")
    return report


def load_multi_delivery_verification_budget(repository, request, order, reserved, *, cancellation_token=None):
    return load_delivery_verification_budget(repository, request, order, reserved,
                                             cancellation_token=cancellation_token, _multi=True)


@audit_scope
def load_delivery_verification_budget(repository, request, order, reserved, *, cancellation_token=None, _multi=False):
    """Revalidate a frozen verification result after import changed the live stage."""
    root, _ = _binding(request, order, multi=_multi)
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    budget = _verification_budget_snapshot(before["run"], reserved)
    if SUCCESS not in before["run"] or "verification" not in before["run"][SUCCESS]:
        return budget
    raw = _read(_paths(root, "verification")[0])
    baseline = _decode(raw)
    report = _inspect_delivery_preparation_settlement(repository, request, order, baseline,
        stage="verification", mode="complete", cancellation_token=cancellation_token, frozen_verification=True,
        historical=before["run"].get("status") in {"failed", "canceled", "succeeded"}, _multi=_multi)
    if (_bytes(budget) != _bytes({**report, "settlement_performed": True})
            or repository.get_run_with_order(request.runtime.run_id) != before
            or _read(_paths(root, "verification")[0]) != raw):
        raise ValueError("supervised verification budget changed")
    return copy.deepcopy(budget)


def _preparation_budget_snapshot(root, run, prepared):
    """Select the structural export budget; not a proof or dispatch approval."""
    ledger = run.get(SUCCESS)
    if SUCCESS not in run and not any(os.path.lexists(path) for path in _paths(root, "preparation")):
        return prepared
    if (not isinstance(ledger, dict) or "preparation" not in ledger
            or not set(ledger) <= {"verification", "preparation"}):
        raise ValueError("preparation supervision requires a committed success seal before export")
    entry = ledger["preparation"]
    report = entry.get("report") if isinstance(entry, dict) else None
    if (not isinstance(report, dict) or report.get("phase") != "complete" or report.get("stage") != "preparation"
            or report.get("settlement_performed") is not True
            or not all(_seconds(report.get(k)) for k in ("charged_seconds", "remaining_seconds"))
            or type(report.get("reserved_epochs")) is not int or report["reserved_epochs"] != prepared.get("reserved_epochs")
            or _bytes(entry) != _bytes(_success_entry(report, prepared))):
        raise ValueError("supervised preparation budget differs from its prepared snapshot")
    return report


def _original_prepared(repository, request, order, run, *, _multi=False):
    current = run.get(FIELD)
    if isinstance(current, dict) and current.get("phase") == "prepared":
        return current
    from dsnnml.service.tpe_delivery_recovery_supervision import (
        load_multi_recovery_export_prepared,
        load_recovery_export_prepared,
    )

    return (load_multi_recovery_export_prepared if _multi else load_recovery_export_prepared)(repository, request, order)


def _load_live_prepared(repository, request, order, root, source_id, token, *, _multi=False):
    from dsnnml.service.tpe_delivery_recovery import (
        _load_prepared_delivery_recovery,
        load_multi_delivery_execution_prepared,
        load_prepared_delivery_recovery,
        load_prepared_multi_delivery_recovery,
    )

    run = repository.get_run_with_order(request.runtime.run_id)["run"]
    current = run.get(FIELD, {})
    phase = current.get("phase")
    if phase == "prepared" and run.get("status") == "running":
        return (load_prepared_multi_delivery_recovery if _multi else load_prepared_delivery_recovery)(
            repository, root.parent, source_id, request.runtime.run_id, cancellation_token=token)
    if _multi:
        return load_multi_delivery_execution_prepared(repository, root.parent, source_id, request.runtime.run_id,
                                                      cancellation_token=token)
    return _load_prepared_delivery_recovery(repository, root.parent, source_id, request.runtime.run_id,
        cancellation_token=token, executing=phase == "executing", terminal=phase in {"exported", "failed", "canceled"},
        _historical=True)


@reuse_multi_delivery_budget
def load_multi_delivery_preparation_budget(repository, request, order, prepared, *, cancellation_token=None):
    """Revalidate the vector import's supervised budget before export admission."""
    return load_delivery_preparation_budget(repository, request, order, prepared,
                                            cancellation_token=cancellation_token, _multi=True)


@audit_scope
def load_delivery_preparation_budget(repository, request, order, prepared, *, cancellation_token=None, _multi=False):
    """Read the verified pre-export balance, without claiming or authorizing export.

    Original prepared bytes retain observed import time. The separate success
    report replaces that time with its owner-observed upper bound. A preceding
    verification seal cannot stand in for the completed import's own seal.
    """
    root, _ = _binding(request, order, multi=_multi)
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    if _multi and (before["run"].get("status") not in {"running", "succeeded", "failed", "canceled"} or before["run"].get(FIELD, {}).get("phase") not in {
            "prepared", "executing", "exported", "failed", "canceled"}):
        raise ValueError("multi preparation budget requires a live imported execution")
    if (not isinstance(before, dict) or before["order"] != order
            or before["run"].get("status") not in {"running", "failed", "canceled", "succeeded"} or not isinstance(prepared, dict)
            or prepared.get("phase") != "prepared"
            or _original_prepared(repository, request, order, before["run"], _multi=_multi) != prepared):
        raise ValueError("preparation budget requires its protected original prepared result")
    ledger = before["run"].get(SUCCESS)
    closed = _frozen_closed_status(repository, root, before, cancellation_token, _multi=_multi) if before["run"].get("status") != "running" else None
    paths = _paths(root, "preparation")
    budget = _preparation_budget_snapshot(root, before["run"], prepared)
    supervised = budget is not prepared
    raw = [_read(path) for path in paths] if supervised else None
    if supervised:
        report = _inspect_delivery_preparation_settlement(repository, request, order, _decode(raw[0]),
            stage="preparation", mode="complete", cancellation_token=cancellation_token, frozen_preparation=True,
            historical=closed is not None, _multi=_multi)
        if _bytes(ledger["preparation"]) != _bytes(_success_entry(report, prepared)):
            raise ValueError("supervised preparation budget differs from its prepared snapshot")
        budget = {**report, "settlement_performed": True}
    else:
        budget = prepared
    if (_load_live_prepared(repository, request, order, root, prepared["source_run_id"], cancellation_token, _multi=_multi) != prepared
            or repository.get_run_with_order(request.runtime.run_id) != before
            or _original_prepared(repository, request, order, before["run"], _multi=_multi) != prepared
            or (closed is not None and _frozen_closed_status(repository, root, before, cancellation_token, _multi=_multi) != closed)
            or (raw is not None and [_read(path) for path in paths] != raw)
            or (not supervised and any(os.path.lexists(path) for path in paths))):
        raise ValueError("preparation budget or completed checkpoint evidence changed")
    return copy.deepcopy(budget)


def _paths(root, stage):
    if stage not in ("verification", "preparation"):
        raise ValueError("delivery supervision stage must be verification or preparation")
    return tuple(root / ("tpe-delivery-" + stage + "-" + name + ".json")
                 for name in ("baseline", "start", "exit"))


def _require_verification_seal(root, run):
    if any(os.path.lexists(path) for path in _paths(root, "verification")):
        ledger = run.get(SUCCESS)
        if not isinstance(ledger, dict) or "verification" not in ledger:
            raise ValueError("verification supervision requires a committed success seal before import")


def _capture(repository, request, order, stage, *, _multi=False):
    root, _ = _binding(request, order, multi=_multi)
    _paths(root, stage)
    before = repository.get_run_with_order(request.runtime.run_id)
    records = capture_delivery_authorities(repository, before, _contract=MULTI_CONTRACT if _multi else CONTRACT)
    if len(records) < 2 or before["order"] != order or before["run"].get("status") != "running":
        raise ValueError("delivery preparation supervision requires a running retry")
    current, source = records[-1]["run"], records[-2]["run"]
    if any(key in current for key in ("tpe_recovery_reservation", "tpe_delivery_reservation", "tpe_publication",
                                      "tpe_export_settlement", "tpe_recovery_export_settlement", "tpe_supervised_settlement",
                                      "tpe_selection_settlement", SETTLEMENT)):
        raise ValueError("delivery preparation supervision found another consumed opportunity")
    ready = current.get(FIELD)
    if stage == "verification":
        if FIELD in current or SUCCESS in current:
            raise ValueError("verification supervision must precede its claim")
        source_field = _source_bill_field(source)
        budget = source.get(source_field)
        if source_field in {"tpe_export_settlement", "tpe_publication_settlement"} and "tpe_selection_settlement" in source and not _multi:
            from dsnnml.service.tpe_selection_supervision import inspect_selection_delivery_closure

            inspect_selection_delivery_closure(root.parent / source["job_id"], records[-2], records[:-1])
            # Startup binds the actual failed ancestor; the supervised worker
            # must independently prove all stopped stages and cumulative costs.
        elif source_field == "tpe_selection_settlement" and not _multi:
            from dsnnml.service.tpe_selection_supervision import _closed_entry

            _closed_entry(root.parent / source["job_id"], records[-2], records[:-1])
            # Bind the exact closed source and ancestors at supervisor startup;
            # the worker independently revalidates actual stop and numerical cost.
        elif source_field == "tpe_finalization" and not _multi:
            from dsnnml.service.tpe_completion import inspect_selected_finalization_binding

            inspect_selected_finalization_binding(root.parent / source["job_id"], records[-2], records[:-1])
            # Bind only the original failed finalization and full ancestry.
            # The owned verifier still rechecks numerical publication and costs.
        elif source_field == "tpe_finalization" and _multi:
            from dsnnml.service.tpe_failure_completion import _final

            source_root = root.parent / source["job_id"]
            _closed_stage_status(source_root, records[-2])
            directory = source_root / "tpe-finalization-failure-completion"
            entry = _decode(_read(directory / "entry.json"))
            if (not isinstance(entry, dict) or entry.get("version") != "tpe-failure-completion-v1"
                    or entry.get("run_id") != source["job_id"] or not isinstance(entry.get("before_run"), dict)
                    or not all(key in entry for key in ("finished_at", "error"))
                    or _bytes(_final(entry)) != _bytes(source)
                    or _read(directory / "run.json") != _bytes(source)):
                raise ValueError("verification supervision requires protected finalization closure")
            # This is only an owner baseline. The supervised verification must
            # independently reprove all numerical evidence before reservation.
        elif source_field == "tpe_delivery_reservation" and not _multi:
            from dsnnml.service.tpe_failure_completion import _digest, _final

            source_root = root.parent / source["job_id"]
            _closed_stage_status(source_root, records[-2])
            directory = source_root / "tpe-preexport-failure-completion"
            raw = _read(directory / "entry.json")
            entry = _decode(raw)
            proof = entry.get("evidence") if isinstance(entry, dict) else None
            if (not isinstance(entry, dict) or entry.get("version") != "tpe-failure-completion-v1"
                    or entry.get("run_id") != source["job_id"] or not isinstance(entry.get("before_run"), dict)
                    or not all(key in entry for key in ("finished_at", "error"))
                    or source.get("status") != "failed" or _final(entry) != source
                    or _read(directory / "run.json") != _bytes(source) or raw != _bytes(entry)
                    or not isinstance(proof, dict) or proof.get("version") != "linux-tpe-preexport-failure-v1"
                    or proof.get("bill_sha256") != _digest(budget)
                    or any(proof.get(key) != budget.get(key) for key in ("charged_seconds", "remaining_seconds", "reserved_epochs"))):
                raise ValueError("verification supervision requires protected preexport selection closure")
            # A selection bill has no execution-settlement flag. This binds the
            # owner baseline only; the supervised worker must reprove it fully.
        elif not isinstance(budget, dict) or budget.get("settlement_performed") is not True:
            raise ValueError("verification supervision requires a protected source bill")
    else:
        _require_verification_seal(root, current)
        if (not isinstance(ready, dict) or ready.get("phase") != "reserved"
                or ready.get("source_run_id") != source["job_id"] or ready.get("child_run_id") != current["job_id"]
                or ready.get("version") != "tpe-delivery-recovery-reservation-v1"
                or ready.get("recovery_authorized") is not False):
            raise ValueError("import supervision requires its protected unused reservation")
        if SUCCESS in current and (not isinstance(current[SUCCESS], dict) or set(current[SUCCESS]) != {"verification"}):
            raise ValueError("import supervision requires only the preceding verification success")
        budget = _verification_budget_snapshot(current, ready)
    if (not _seconds(budget.get("charged_seconds")) or not _seconds(budget.get("remaining_seconds"))
            or budget["remaining_seconds"] <= 0 or type(budget.get("reserved_epochs")) is not int
            or budget["reserved_epochs"] < 0):
        raise ValueError("delivery preparation supervision budget is invalid")
    check_delivery_authorities(repository, records)
    return {"version": "tpe-delivery-preparation-baseline-v1", "stage": stage, "authorities": list(records)}


def _stage_binding(request, order, stage, baseline, *, _multi=False):
    root, binding = _binding(request, order, multi=_multi)
    _paths(root, stage)
    if (not isinstance(baseline, dict) or set(baseline) != {"version", "stage", "authorities"}
            or baseline["version"] != "tpe-delivery-preparation-baseline-v1" or baseline["stage"] != stage
            or not isinstance(baseline["authorities"], list) or len(baseline["authorities"]) < 2
            or any(not isinstance(item, dict) or not isinstance(item.get("run"), dict)
                   or not isinstance(item.get("order"), dict) for item in baseline["authorities"])
            or baseline["authorities"][-1].get("order") != order
            or baseline["authorities"][-1].get("run", {}).get("job_id") != request.runtime.run_id):
        raise ValueError("delivery preparation baseline differs from request")
    if any(item["run"].get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT)
           for item in baseline["authorities"]):
        raise ValueError("delivery preparation baseline contract differs")
    version = "tpe-multi-delivery-preparation-supervision-v1" if _multi else "tpe-delivery-preparation-supervision-v1"
    return root, {**binding, "version": version, "stage": stage,
                  "baseline_sha256": hashlib.sha256(_bytes(baseline)).hexdigest()}


class TPEDeliveryPreparationStopRecorder:
    """One-shot owner hooks; cannot reopen an interrupted start or authorize work."""

    _multi = False

    def __init__(self, repository, request, order, *, stage):
        self.repository = repository
        self.request, self.order = copy.deepcopy((request, order))
        self.stage = stage
        self.baseline = _capture(repository, self.request, self.order, stage, _multi=self._multi)
        self.root, self.binding = _stage_binding(self.request, self.order, stage, self.baseline, _multi=self._multi)
        self.armed = self.recorded = False

    def arm(self):
        with self.repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            self._arm()

    def _arm(self):
        paths = _paths(self.root, self.stage)
        if (self.armed or self.recorded or any(os.path.lexists(path) for path in paths)
                or os.path.lexists(self.root / "tpe-delivery-recovery")
                or _capture(self.repository, self.request, self.order, self.stage, _multi=self._multi) != self.baseline
                or _stage_binding(self.request, self.order, self.stage, self.baseline, _multi=self._multi) != (self.root, self.binding)):
            raise ValueError("delivery preparation supervision requires its unused start state")
        _publish(paths[0], self.baseline)
        _publish(paths[1], self.binding)
        self.armed = True

    def record(self, stopped):
        if not self.armed or self.recorded:
            raise ValueError("delivery preparation stop requires its armed owner")
        stopped = copy.deepcopy(stopped)
        _validate_stop(stopped, binding=self.binding, root=self.root)
        paths = _paths(self.root, self.stage)
        if _decode(_read(paths[0])) != self.baseline or _decode(_read(paths[1])) != self.binding:
            raise ValueError("delivery preparation supervision start changed")
        _publish(paths[2], {"binding": self.binding, "stopped": stopped, "recovery_authorized": False})
        self.recorded = True


class MultiTPEDeliveryPreparationStopRecorder(TPEDeliveryPreparationStopRecorder):
    """Vector request-bound owned stop; does not validate model or budget proof."""

    _multi = True


def inspect_multi_delivery_preparation_stopped(request, order, baseline, *, stage):
    return inspect_delivery_preparation_stopped(request, order, baseline, stage=stage, _multi=True)


def inspect_delivery_preparation_stopped(request, order, baseline, *, stage, _multi=False):
    """Read a pinned owner observation; no current authority, tensors or bill approval."""
    root, binding = _stage_binding(request, order, stage, baseline, _multi=_multi)
    paths = _paths(root, stage)
    raw = [_read(path) for path in paths]
    receipt = _decode(raw[2])
    if (_decode(raw[0]) != baseline or _decode(raw[1]) != binding or not isinstance(receipt, dict)
            or set(receipt) != {"binding", "stopped", "recovery_authorized"}
            or receipt["binding"] != binding or receipt["recovery_authorized"] is not False):
        raise ValueError("delivery preparation stopped evidence differs from its start")
    _validate_stop(receipt["stopped"], binding=binding, root=root)
    if [_read(path) for path in paths] != raw:
        raise ValueError("delivery preparation stopped evidence changed")
    return {"version": "tpe-delivery-preparation-stop-evidence-v1", "stage": stage,
            "run_id": request.runtime.run_id, "baseline_sha256": binding["baseline_sha256"],
            "receipt_sha256": hashlib.sha256(raw[2]).hexdigest(),
            "elapsed_seconds_upper_bound": receipt["stopped"]["elapsed_seconds"],
            "exitcode": receipt["stopped"]["tree"]["exitcode"], "timed_out": receipt["stopped"]["timed_out"],
            "tree_exit_status": "observed_empty_owned_job", "recovery_authorized": False,
            "settlement_performed": False,
            "pending_checks": ["current_authorities", "phase_and_numerical_evidence", "cumulative_settlement",
                               "complete_checkpoint_origin", "new_attempt_admission"]}


def inspect_delivery_preparation_settlement(repository, request, order, baseline, *, stage, mode,
                                            cancellation_token=None):
    """Inspect a running Run only; closed sources use their separate read-only entry."""
    return _inspect_delivery_preparation_settlement(repository, request, order, baseline, stage=stage, mode=mode,
                                                     cancellation_token=cancellation_token)


def inspect_multi_delivery_preparation_settlement(repository, request, order, baseline, *, stage, mode,
                                                  cancellation_token=None):
    return _inspect_delivery_preparation_settlement(repository, request, order, baseline, stage=stage, mode=mode,
                                                     cancellation_token=cancellation_token, _multi=True)


def _inspect_delivery_preparation_settlement(repository, request, order, baseline, *, stage, mode,
                                             cancellation_token=None, historical=False, frozen_verification=False,
                                             frozen_preparation=False, closed_status="failed", _multi=False):
    """Revalidate a stopped stage and its source; never approve import.

    Complete mode computes one stage's cost without persisting a failure bill.
    Preparation uses the preceding sealed verification's supervised budget when present.
    Partial target bytes are never promoted by a failure settlement.
    """
    from dsnnml.service.tpe_delivery_recovery import (
        inspect_delivery_recovery,
        inspect_multi_delivery_recovery,
    )

    if closed_status not in {"failed", "canceled"} or (closed_status == "canceled" and (not historical or mode != "failed")):
        raise ValueError("canceled preparation inspection requires historical failed-stage accounting")
    if mode not in ("interrupted", "failed", "complete") or (
            historical and mode == "complete" and not (frozen_verification or frozen_preparation)):
        raise ValueError("preparation inspection requires interrupted, failed or live complete mode")
    root, _ = _stage_binding(request, order, stage, baseline, _multi=_multi)
    def stop():
        return inspect_delivery_preparation_stopped(request, order, baseline, stage=stage, _multi=_multi)
    stopped = stop()
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    completed = (historical and mode == "complete" and (frozen_verification or frozen_preparation)
                 and before["run"].get("status") == "succeeded")
    canceled = (historical and mode == "complete" and (frozen_verification or frozen_preparation)
                and before["run"].get("status") == "canceled")
    closed = (_frozen_closed_status(repository, root, before, cancellation_token, _multi=_multi) if completed or canceled else
              _closed_stage_status(root, before, status=closed_status)) if historical else None
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                               _contract=MULTI_CONTRACT if _multi else CONTRACT)
    original = baseline["authorities"]
    if (len(authorities) != len(original) or _bytes(list(authorities[:-1])) != _bytes(original[:-1])
            or before["order"] != order or before["run"].get("status") != (
                "succeeded" if completed else "canceled" if canceled else closed_status if historical else "running")
            or original[-1]["run"].get("status") != "running"):
        raise ValueError("preparation settlement authority differs from supervised baseline")
    start_run, run = original[-1]["run"], before["run"]
    if frozen_preparation and (stage != "preparation" or mode != "complete" or SETTLEMENT in run):
        raise ValueError("frozen preparation inspection mode invalid")
    if SUCCESS in run and (not isinstance(run[SUCCESS], dict) or not run[SUCCESS]
                          or not set(run[SUCCESS]) <= {"verification", "preparation"}):
        raise ValueError("invalid supervised preparation ledger")
    if SUCCESS in start_run and (stage != "preparation" or not isinstance(start_run[SUCCESS], dict)
                                or set(start_run[SUCCESS]) != {"verification"}):
        raise ValueError("invalid preparation baseline supervision ledger")
    lifecycle = {"status", "finished_at", "error"} if historical and not completed else set()
    comparison_run = _decode(closed)["before_run"] if completed else run
    success_fields = {SUCCESS}
    if (frozen_verification or frozen_preparation) and run.get(FIELD, {}).get("phase") in {"executing", "exported", "failed", "canceled"}:
        # This proof authenticates prior preparation only, not the later export bill.
        success_fields.add("tpe_recovery_export_settlement")
        if run[FIELD]["phase"] == "exported":
            # Publication separately verifies its claim, bill, files and owner
            # receipt. Those later fields neither prove nor replace preparation.
            success_fields.update({"tpe_publication", "tpe_publication_settlement"})
    # Closing may update lifecycle metadata, never another stage or budget.
    if (_bytes({k: v for k, v in comparison_run.items() if k not in {FIELD, SETTLEMENT} | lifecycle | success_fields})
            != _bytes({k: v for k, v in start_run.items() if k not in {FIELD, SUCCESS} | lifecycle})
            or any(k in start_run for k in (SETTLEMENT, "tpe_recovery_reservation", "tpe_delivery_reservation",
                "tpe_export_settlement", "tpe_recovery_export_settlement", "tpe_supervised_settlement", "tpe_publication"))):
        raise ValueError("preparation settlement Run changed outside its stage")
    source_id = original[-2]["run"]["job_id"]
    child_id = request.runtime.run_id
    # The live lifecycle and stage were checked above. Re-reading an earlier
    # proof after publication is observation, never a new execution opportunity.
    observe_prior = historical or frozen_verification or frozen_preparation
    def inspect():
        if _multi:
            return inspect_multi_delivery_recovery(repository, root.parent, source_id, child_id,
                                                   cancellation_token=cancellation_token)
        return inspect_delivery_recovery(repository, root.parent, source_id, child_id,
                                          cancellation_token=cancellation_token, _historical=observe_prior)
    evidence = inspect()
    base = {"version": "tpe-delivery-recovery-reservation-v1", "phase": "verifying",
            "source_run_id": source_id, "child_run_id": child_id, "recovery_authorized": False}
    if stage == "verification":
        if FIELD in start_run or SUCCESS in start_run:
            raise ValueError("verification settlement baseline already consumed")
        budget = evidence
    else:
        ready = start_run.get(FIELD)
        elapsed = ready.get("verification_elapsed_seconds") if isinstance(ready, dict) else None
        if not _seconds(elapsed) or elapsed >= evidence["remaining_seconds"]:
            raise ValueError("preparation baseline verification time invalid")
        expected = {**base, "phase": "reserved", "evidence": evidence,
                    "verification_elapsed_seconds": elapsed, "charged_seconds": evidence["charged_seconds"] + elapsed,
                    "remaining_seconds": evidence["remaining_seconds"] - elapsed,
                    "reserved_epochs": evidence["reserved_epochs"]}
        if _bytes(ready) != _bytes(expected):
            raise ValueError("preparation baseline differs from verified source")
        base = {**ready, "phase": "preparing"}
        budget = load_delivery_verification_budget(repository, request, order, ready,
                                                   cancellation_token=cancellation_token, _multi=_multi)
        original_ledger = start_run.get(SUCCESS, {})
        if original_ledger and (_bytes(original_ledger) != _bytes({"verification": run.get(SUCCESS, {}).get("verification")})):
            raise ValueError("preparation baseline supervision ledger changed")
    current = run.get(FIELD)
    live = current
    if (frozen_verification or frozen_preparation) and isinstance(live, dict) and live.get("phase") in {"executing", "exported", "failed", "canceled"}:
        live = _original_prepared(repository, request, order, run, _multi=_multi)
    if frozen_preparation:
        ledger = run.get(SUCCESS)
        current = ledger.get("preparation", {}).get("result") if isinstance(ledger, dict) else None
        if not isinstance(current, dict) or _bytes(current) != _bytes(live):
            raise ValueError("frozen preparation differs from protected original result")
    if frozen_verification:
        if stage != "verification" or mode != "complete":
            raise ValueError("frozen verification inspection mode invalid")
        ledger = run.get(SUCCESS)
        if (not isinstance(ledger, dict) or "verification" not in ledger
                or not set(ledger) <= {"verification", "preparation"} or not isinstance(live, dict)
                or live.get("phase") not in {"reserved", "preparing", "prepared", "preparation_failed"}):
            raise ValueError("frozen verification lacks its protected result or valid successor")
        current = ledger["verification"].get("result") if isinstance(ledger["verification"], dict) else None
        if (not isinstance(current, dict) or any(_bytes(live.get(k)) != _bytes(v)
                for k, v in current.items() if k not in {"phase", "charged_seconds", "remaining_seconds"})):
            raise ValueError("successor no longer retains the verified reservation")
        if live["phase"] in {"reserved", "preparing"} and _bytes(live) != _bytes({**current, "phase": live["phase"]}):
            raise ValueError("successor claim differs from verified reservation")
    observed, error = None, None
    expected = base
    if mode == "complete":
        if (not isinstance(current, dict) or stopped["exitcode"] != 0 or stopped["timed_out"]):
            raise ValueError("completed preparation conflicts with owned worker outcome")
        observed = current.get(stage + "_elapsed_seconds")
        if (not _seconds(observed) or observed >= budget["remaining_seconds"]
                or observed > stopped["elapsed_seconds_upper_bound"]):
            raise ValueError("completed preparation observed clock invalid")
        if stage == "verification":
            expected = {**base, "phase": "reserved", "evidence": evidence,
                        "verification_elapsed_seconds": observed,
                        "charged_seconds": evidence["charged_seconds"] + observed,
                        "remaining_seconds": evidence["remaining_seconds"] - observed,
                        "reserved_epochs": evidence["reserved_epochs"]}
        else:
            # A success status alone cannot promote a partial copied checkpoint.
            if not frozen_preparation and current.get("phase") != "prepared":
                raise ValueError("completed preparation requires its unused prepared state")
            expected = _load_live_prepared(repository, request, order, root, source_id, cancellation_token, _multi=_multi)
    elif mode == "failed":
        if not isinstance(current, dict):
            raise ValueError("preparation failure lacks protected terminal state")
        time_key = stage + "_elapsed_seconds"
        observed, error = current.get(time_key), current.get("error_type")
        if (not _seconds(observed) or observed > stopped["elapsed_seconds_upper_bound"]
                or not isinstance(error, str) or not error):
            raise ValueError("preparation failure clock or error invalid")
        expected = {**base, "phase": stage + "_failed", time_key: observed, "error_type": error}
        if stage == "preparation":
            if type(current.get("artifacts_may_exist")) is not bool:
                raise ValueError("preparation failure artifact observation invalid")
            expected.update(charged_seconds=budget["charged_seconds"] + observed,
                            remaining_seconds=max(0., budget["remaining_seconds"] - observed),
                            artifacts_may_exist=current["artifacts_may_exist"])
    if _bytes(current) != _bytes(expected):
        raise ValueError("preparation outcome differs from explicit settlement mode")
    if closed_status == "canceled" and error != "CancellationRequested":
        raise ValueError("canceled preparation requires its recorded cancellation exception")
    upper = stopped["elapsed_seconds_upper_bound"]
    charged, remaining = budget["charged_seconds"] + upper, max(0., budget["remaining_seconds"] - upper)
    if not all(_seconds(value) for value in (charged, remaining)):
        raise ValueError("preparation cumulative accounting is invalid")
    if inspect() != evidence or stop() != stopped:
        raise ValueError("preparation settlement evidence changed")
    check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    if mode == "complete" and stage == "preparation":
        if _load_live_prepared(repository, request, order, root, source_id, cancellation_token, _multi=_multi) != expected:
            raise ValueError("completed import evidence changed")
        check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
        if stop() != stopped:
            raise ValueError("completed import stopped evidence changed")
    report = {"version": "tpe-preparation-settlement-v1", "source_run_id": source_id, "child_run_id": child_id,
              "stage": stage, "phase": mode, "stage_phase": current["phase"],
              "baseline_sha256": stopped["baseline_sha256"], "stopped_receipt_sha256": stopped["receipt_sha256"],
              "source_evidence": evidence, "stage_seconds_observed": observed, "stage_seconds_upper_bound": upper,
              "charged_seconds": charged, "remaining_seconds": remaining, "reserved_epochs": budget["reserved_epochs"],
              "error_type": error, "settlement_performed": False, "recovery_authorized": False,
              "import_authorized": False, "run_success_authorized": False}
    stored = run.get(SETTLEMENT)
    if stored is not None and not frozen_verification and _bytes(stored) != _bytes({**report, "settlement_performed": True}):
        raise ValueError("preparation settlement conflicts with protected bill")
    if frozen_verification:
        if _bytes(run[SUCCESS]["verification"]) != _bytes(_success_entry(report, current)):
            raise ValueError("frozen verification bill differs from current evidence")
        if live["phase"] in {"prepared", "preparation_failed"}:
            duration = live.get("preparation_elapsed_seconds")
            if (not all(_seconds(live.get(k)) for k in ("preparation_elapsed_seconds", "charged_seconds", "remaining_seconds"))
                    or live.get("charged_seconds") != charged + duration
                    or live.get("remaining_seconds") != max(0., remaining - duration)):
                raise ValueError("successor import did not retain effective verification budget")
    elif SUCCESS in run:
        expected_ledger = dict(start_run.get(SUCCESS, {}))
        if mode == "complete" and stage in run[SUCCESS]:
            expected_ledger[stage] = _success_entry(report, current)
        if _bytes(run[SUCCESS]) != _bytes(expected_ledger):
            raise ValueError("completed preparation conflicts with protected success snapshot")
    if closed is not None and ((_frozen_closed_status(repository, root, before, cancellation_token, _multi=_multi) if completed or canceled else
                               _closed_stage_status(root, before, status=closed_status)) != closed):
        raise ValueError("closed preparation lifecycle changed during inspection")
    return report


def seal_multi_delivery_preparation_success(repository, request, order, baseline, *, stage, cancellation_token=None):
    return seal_delivery_preparation_success(repository, request, order, baseline, stage=stage,
                                             cancellation_token=cancellation_token, _multi=True)


def seal_delivery_preparation_success(repository, request, order, baseline, *, stage, cancellation_token=None, _multi=False):
    """Pin a completed stage and cost atomically; the entry alone is not admission.

    The immutable result keeps observed stage time distinct from supervision time.
    Owned import/export actions must separately revalidate the saved budget.
    """
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                               _contract=MULTI_CONTRACT if _multi else CONTRACT)
    report = (inspect_multi_delivery_preparation_settlement if _multi else inspect_delivery_preparation_settlement)(
        repository, request, order, baseline, stage=stage, mode="complete", cancellation_token=cancellation_token)
    entry = _success_entry(report, before["run"][FIELD])
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_before_preparation_success_seal")
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        ledger = dict(before["run"].get(SUCCESS, {}))
        if stage in ledger:
            if _bytes(ledger[stage]) != _bytes(entry):
                raise ValueError("preparation success seal conflicts with existing snapshot")
            return copy.deepcopy(entry), True
        repository._upsert_run(connection, {**before["run"], SUCCESS: {**ledger, stage: entry}})
    return entry, False


def inspect_closed_multi_delivery_preparation(repository, request, order, *, cancellation_token=None,
                                               _closed_status="failed"):
    """Reprove closed vector preparation with its owned stop and source pins."""
    return inspect_closed_delivery_preparation(repository, request, order, cancellation_token=cancellation_token,
                                               _closed_status=_closed_status, _multi=True)


def inspect_closed_delivery_preparation(repository, request, order, *, cancellation_token=None, _closed_status="failed",
                                       _multi=False):
    """Reload a failed Run's existing bill and pins; no new settlement or admission.

    A failure status is not evidence that a process stopped. Both the original
    owner receipt and numerical source evidence must still pass inspection.
    """
    root, _ = _binding(request, order, multi=_multi)
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    run = before.get("run") if isinstance(before, dict) else None
    saved = run.get(SETTLEMENT) if isinstance(run, dict) else None
    if _closed_status not in {"failed", "canceled"}:
        raise ValueError("invalid closed preparation lifecycle")
    if (not isinstance(saved, dict) or saved.get("settlement_performed") is not True
            or run.get("status") != _closed_status or before.get("order") != order
            or not isinstance(run.get("finished_at"), str) or not run["finished_at"].strip()
            or not isinstance(run.get("error"), str) or not run["error"].strip()):
        raise ValueError("closed preparation requires a failed Run with its committed bill and closure metadata")
    stage, mode = saved.get("stage"), saved.get("phase")
    paths = _paths(root, stage)
    raw, status = _read(paths[0]), _closed_stage_status(root, before, status=_closed_status)
    baseline = _decode(raw)
    report = _inspect_delivery_preparation_settlement(repository, request, order, baseline, stage=stage, mode=mode,
        cancellation_token=cancellation_token, historical=True, closed_status=_closed_status, _multi=_multi)
    if (_bytes(saved) != _bytes({**report, "settlement_performed": True})
            or repository.get_run_with_order(request.runtime.run_id) != before
            or _read(paths[0]) != raw or _read(root / "status.json") != status):
        raise ValueError("closed preparation bill or lifecycle changed")
    return copy.deepcopy(saved)


def settle_multi_delivery_preparation_supervision(repository, request, order, baseline, *, stage, mode,
                                                  cancellation_token=None):
    return settle_delivery_preparation_supervision(repository, request, order, baseline, stage=stage, mode=mode,
                                                    cancellation_token=cancellation_token, _multi=True)


def settle_delivery_preparation_supervision(repository, request, order, baseline, *, stage, mode,
                                            cancellation_token=None, _multi=False):
    """Persist one revalidated failed-stage bill with whole-lineage CAS, no retry."""
    if mode not in ("interrupted", "failed"):
        raise ValueError("only failed or interrupted preparation can use the failure ledger")
    before = copy.deepcopy(repository.get_run_with_order(request.runtime.run_id))
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                               _contract=MULTI_CONTRACT if _multi else CONTRACT)
    report = (inspect_multi_delivery_preparation_settlement if _multi else inspect_delivery_preparation_settlement)(
        repository, request, order, baseline, stage=stage, mode=mode, cancellation_token=cancellation_token)
    saved = {**report, "settlement_performed": True}
    if cancellation_token is not None:
        cancellation_token.raise_if_requested("tpe_before_preparation_settlement")
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        existing = before["run"].get(SETTLEMENT)
        if existing is not None:
            if _bytes(existing) != _bytes(saved):
                raise ValueError("preparation settlement conflicts with committed bill")
            return existing, True
        repository._upsert_run(connection, {**before["run"], SETTLEMENT: saved})
    return saved, False
