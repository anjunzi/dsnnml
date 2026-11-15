"""Trusted-owner cancellation between proved completed and unstarted stages."""

import copy
import hashlib
import os
from datetime import datetime
from pathlib import Path

from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)


def require_publication_unstarted(root, run):
    """No execution claim, owner intent, receipt or final target may exist."""
    from dsnnml.service.tpe_publication import _targets

    paths = [*_targets(root).values(), root / "card.json", *[root / name for name in (
        "tpe-publication.json", "tpe-publication-source-bill.json", "tpe-publication-supervision-start.json",
        "tpe-publication-supervised-exit.json")]]
    if (any(key in run for key in ("tpe_publication", "tpe_publication_settlement", "tpe_completion"))
            or any(os.path.lexists(path) for path in paths)):
        raise ValueError("prepublication cancellation requires an unstarted publication")


def inspect_prepublication_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=False)


def inspect_closed_prepublication_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=True)


def require_export_unstarted(root, run):
    """A completed training may have a reserved selection, never an export start."""
    require_publication_unstarted(root, run)
    reserved = run.get("tpe_delivery_reservation")
    if (("tpe_delivery_reservation" in run and (not isinstance(reserved, dict) or reserved.get("phase") != "reserved"))
            or any(key in run for key in ("tpe_export_settlement", "tpe_delivery_recovery", "tpe_recovery_export_settlement"))
            or any(os.path.lexists(root / name) for name in ("tpe-delivery", "tpe-export-reserved.json",
                "tpe-export-supervision-start.json", "tpe-export-supervised-exit.json"))):
        raise ValueError("preexport cancellation requires an unstarted ordinary export")


def _preexport_bill(repository, root, run, token, *, _multi=False):
    if "tpe_selection_settlement" in run:
        from dsnnml.service.tpe_selection_supervision import (
            _request_for,
            inspect_completed_selection,
        )

        if _multi:
            raise ValueError("supervised selection cancellation is scalar only")
        order = repository.get_run_with_order(root.name)["order"]
        return inspect_completed_selection(repository, _request_for(root, order), order,
                                           _closed_preexport=run.get("status") == "canceled")
    if "tpe_delivery_reservation" not in run:
        from dsnnml.service.tpe_delivery_reservation import _delivery_source

        return _delivery_source(repository, root.parent, root.name, token, _historical=True, _multi=_multi)[1]
    return inspect_original_selection(repository, root, run["tpe_delivery_reservation"], token, _multi=_multi)


def inspect_original_selection(repository, root, reserved, token, *, _multi=False):
    """Reprove an immutable selection result against actual numerical history.

    The snapshot is not a fake running repository view. Later export readers
    bind it to the original response and current execution independently.
    """
    from dsnnml.service.tpe_attempt_evidence import _seconds
    from dsnnml.service.tpe_delivery_reservation import _delivery_source
    from dsnnml.service.tpe_selection import inspect_tpe_multi_selection, inspect_tpe_selection

    spec, evidence = _delivery_source(repository, root.parent, root.name, token, _historical=True, _multi=_multi)
    elapsed = reserved.get("verification_elapsed_seconds")
    if not _seconds(elapsed) or elapsed >= evidence["remaining_seconds"]:
        raise ValueError("preexport reservation budget is invalid")
    selected = (inspect_tpe_multi_selection if _multi else inspect_tpe_selection)(spec["context"], spec["spec"],
        expected_journal_sha256=evidence["journal_sha256"], timeout_seconds=spec["timeout_seconds"],
        max_reserved_epochs=spec["max_reserved_epochs"])
    def stable(value):
        return {key: item for key, item in value.items() if key != "verification_elapsed_seconds"}
    if not isinstance(reserved.get("selection"), dict) or stable(selected) != stable(reserved["selection"]):
        raise ValueError("preexport reserved selection changed")
    expected = {"version": "tpe-delivery-reservation-v1", "phase": "reserved", "run_id": root.name,
                "delivery_authorized": False, "source": evidence, "selection": reserved["selection"],
                "verification_elapsed_seconds": elapsed, "charged_seconds": evidence["charged_seconds"] + elapsed,
                "remaining_seconds": evidence["remaining_seconds"] - elapsed, "reserved_epochs": evidence["reserved_epochs"]}
    if _bytes(reserved) != _bytes(expected):
        raise ValueError("preexport reservation differs from verified source or budget")
    return reserved


def inspect_preexport_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=False, preexport=True)


def inspect_closed_preexport_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=True, preexport=True)


def _gap_lifecycle_valid(root, run, stage):
    """Recognize failed unstarted history only under its saved exhaustion decision.

    This is structural binding, not numerical approval; the outer inspector
    must independently reprove the original bill and full ancestry.
    """
    if run.get("status") in {"running", "canceled"}:
        return True
    if run.get("status") != "failed" or run.get("internal_execution_contract") != MULTI_CONTRACT:
        return False
    from dsnnml.service.tpe_failure_completion import _final

    directory = root / f"tpe-{stage}-exhaustion-completion"
    if not os.path.lexists(directory / "entry.json") or not os.path.lexists(directory / "run.json"):
        return False
    raw = _read(directory / "entry.json")
    entry = _decode(raw)
    if not isinstance(entry, dict) or not isinstance(entry.get("before_run"), dict):
        return False
    proof = entry.get("evidence")
    return (entry.get("version") == "tpe-failure-completion-v1" and entry.get("run_id") == root.name
        and entry.get("terminal_status", "failed") == "failed" and entry["before_run"].get("status") == "running"
        and all(key in entry for key in ("finished_at", "error")) and _final(entry) == run
        and isinstance(proof, dict) and proof.get("version") == f"tpe-{stage}-exhaustion-evidence-v1"
        and proof.get("phase") == "failed" and proof.get("budget_exhausted") is True
        and raw == _bytes(entry) and _read(directory / "run.json") == _bytes(run))


def require_training_unstarted(root, run=None):
    """No training owner/start may exist after a fully sealed checkpoint import."""
    require_export_unstarted(root, run or {})
    if run is not None:
        prepared, ledger = run.get("tpe_recovery_reservation"), run.get("tpe_retry_preparation_success")
        if (not _gap_lifecycle_valid(root, run, "pretraining") or not isinstance(prepared, dict)
                or prepared.get("phase") != "prepared" or not isinstance(ledger, dict)
                or set(ledger) != {"verification", "preparation"}
                or any(key in run for key in ("tpe_supervised_settlement", "tpe_delivery_reservation",
                                              "tpe_retry_preparation_settlement"))):
            raise ValueError("pretraining cancellation requires its unstarted sealed import")
    if any(os.path.lexists(root / name) for name in ("tpe-retry-prepared.json", "tpe-retry-supervision-start.json",
            "tpe-retry-supervised-exit.json", "tpe/retry-start.json", "tpe/retry-terminal.json")):
        raise ValueError("pretraining cancellation requires unstarted training")


def inspect_pretraining_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=False, pretraining=True)


def inspect_closed_pretraining_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=True, pretraining=True)


def require_recovery_export_unstarted(root, run=None):
    """An imported selected checkpoint is not evidence of an export worker."""
    require_publication_unstarted(root, run or {})
    if run is not None:
        prepared, ledger = run.get("tpe_delivery_recovery"), run.get("tpe_preparation_success")
        if (not _gap_lifecycle_valid(root, run, "recovery-preexport") or not isinstance(prepared, dict)
                or prepared.get("phase") != "prepared" or not isinstance(ledger, dict)
                or set(ledger) != {"verification", "preparation"}
                or any(key in run for key in ("tpe_recovery_export_settlement", "tpe_preparation_settlement",
                    "tpe_delivery_reservation", "tpe_export_settlement", "tpe_recovery_reservation", "tpe_supervised_settlement"))):
            raise ValueError("recovery preexport cancellation requires its unstarted sealed import")
    if any(os.path.lexists(root / name) for name in ("tpe-recovery-export-prepared.json", "tpe-recovery-export-start.json",
            "tpe-recovery-export-exit.json", "tpe-delivery-recovery/execution-prepared.json",
            "tpe-delivery-recovery/execution-terminal.json")):
        raise ValueError("recovery preexport cancellation requires unstarted export")


def inspect_recovery_preexport_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=False, recovery_preexport=True)


def inspect_closed_recovery_preexport_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=True, recovery_preexport=True)


def require_import_unstarted(root, run=None):
    """One sealed verification, no import claim, owner intent or target directory."""
    require_publication_unstarted(root, run or {})
    if run is not None:
        fields = [key for key in ("tpe_recovery_reservation", "tpe_delivery_recovery") if key in run]
        if len(fields) != 1:
            raise ValueError("preimport cancellation requires one reserved verification")
        field = fields[0]
        ledger_field = "tpe_retry_preparation_success" if field == "tpe_recovery_reservation" else "tpe_preparation_success"
        current, ledger = run[field], run.get(ledger_field)
        if (not _gap_lifecycle_valid(root, run, "preimport") or not isinstance(current, dict)
                or current.get("phase") != "reserved" or not isinstance(ledger, dict) or set(ledger) != {"verification"}
                or any(key.startswith("tpe_") and key not in {field, ledger_field} for key in run)):
            raise ValueError("preimport cancellation requires unstarted import and sealed verification")
    paths = [root / name for name in ("tpe", "tpe-delivery-recovery")]
    paths += [root / f"tpe-{kind}-preparation-{name}.json" for kind in ("retry", "delivery")
              for name in ("baseline", "start", "exit")]
    if any(os.path.lexists(path) for path in paths):
        raise ValueError("preimport cancellation requires an unstarted import")


def _preimport_bill(repository, request, order, root, run, token, *, _multi=False):
    if "tpe_delivery_recovery" in run:
        from dsnnml.service.tpe_delivery_preparation_supervision import (
            load_delivery_verification_budget,
            load_multi_delivery_verification_budget,
        )

        budget = (load_multi_delivery_verification_budget if _multi else load_delivery_verification_budget)(
            repository, request, order, run["tpe_delivery_recovery"], cancellation_token=token)
    else:
        from dsnnml.service.tpe_retry_preparation_supervision import (
            _paths,
            inspect_retry_verification_cost,
        )

        baseline = _decode(_read(_paths(root, "verification")[0]))
        budget = inspect_retry_verification_cost(repository, request, order, baseline, cancellation_token=token,
                                                _unstarted=True, _multi=_multi)
    return {**budget, "phase": "reserved"}


def inspect_preimport_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=False, preimport=True)


def inspect_closed_preimport_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=True, preimport=True)


def require_published_before_completion(root, run):
    """Published artifacts are not the Run's committed success decision."""
    publication, bill = run.get("tpe_publication"), run.get("tpe_publication_settlement")
    if ("tpe_completion" in run or "tpe_finalization" in run or os.path.lexists(root / "tpe-completion")
            or not isinstance(publication, dict) or publication.get("phase") != "published"
            or not isinstance(bill, dict) or bill.get("phase") != "published"
            or bill.get("settlement_performed") is not True or bill.get("run_success_authorized") is not False):
        raise ValueError("postpublication cancellation requires settled publication without Run success")


def inspect_postpublication_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=False, postpublication=True)


def inspect_closed_postpublication_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=True, postpublication=True)


def _inspect(repository, jobs_root, run_id, *, cancellation_token, closed, preexport=False, pretraining=False,
             recovery_preexport=False, preimport=False, postpublication=False, _multi=False, _exhausted=False):
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_delivery_preparation_supervision import _closed_stage_status
    from dsnnml.service.tpe_publication import (
        _publication_binding,
        _source_bill,
        _verify_source_bill,
    )

    if sum((preimport, pretraining, preexport, recovery_preexport, postpublication)) > 1:
        raise ValueError("stage cancellation requires one unambiguous stage")
    if type(_exhausted) is not bool or (_exhausted and not _multi):
        raise ValueError("stage exhaustion is an explicit vector-only outcome")
    outcome = "failed" if _exhausted else "canceled"
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    if (run.get("job_id") != run_id or run.get("status") != (outcome if closed else "running")
            or run.get("device") != "cpu" or run.get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT)):
        raise ValueError("prepublication cancellation requires its actual CPU lifecycle")
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                               _contract=MULTI_CONTRACT if _multi else CONTRACT)
    root = Path(jobs_root).absolute() / run_id
    if root.resolve(strict=True) != root:
        raise ValueError("prepublication cancellation workspace redirected")
    raw_order, raw_status = _read(root / "order.json"), _read(root / "status.json")
    replica = _decode(raw_status)
    keys = ("job_id", "order_id", "status", "device", "source_job_id", "root_job_id", "attempt",
            "internal_execution_contract", "delivery_options")
    if (_decode(raw_order) != before["order"] or not isinstance(replica, dict)
            or any(replica.get(key) != run.get(key) for key in keys)):
        raise ValueError("prepublication lifecycle replica differs")
    if closed:
        _closed_stage_status(root, before, status=outcome)
    compiled = (prepare_multi_tpe_order if _multi else prepare_tpe_order)(before["order"], root, run_id)
    context = compiled["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    require_unstarted = (require_published_before_completion if postpublication else require_import_unstarted if preimport else require_recovery_export_unstarted if recovery_preexport else
                         require_training_unstarted if pretraining else
                         require_export_unstarted if preexport else require_publication_unstarted)
    require_unstarted(root, run)
    if postpublication:
        from dsnnml.service.tpe_publication import (
            inspect_multi_publication_settlement,
            inspect_publication_settlement,
        )

        report = (inspect_multi_publication_settlement if _multi else inspect_publication_settlement)(
            repository, request, before["order"], cancellation_token=cancellation_token)
        bill = run["tpe_publication_settlement"]
        if _bytes({**report, "settlement_performed": True}) != _bytes(bill):
            raise ValueError("postpublication cancellation bill differs from stopped publication")
    elif preimport:
        bill = _preimport_bill(repository, request, before["order"], root, run, cancellation_token, _multi=_multi)
    elif recovery_preexport:
        from dsnnml.service.tpe_delivery_preparation_supervision import (
            load_delivery_preparation_budget,
            load_multi_delivery_preparation_budget,
        )

        budget = (load_multi_delivery_preparation_budget if _multi else load_delivery_preparation_budget)(
            repository, request, before["order"], run["tpe_delivery_recovery"], cancellation_token=cancellation_token)
        bill = {**budget, "phase": "prepared"}
    elif pretraining:
        from dsnnml.service.tpe_retry_preparation_supervision import (
            inspect_retry_preparation_history,
        )

        history = inspect_retry_preparation_history(repository, request, before["order"],
            cancellation_token=cancellation_token, _unstarted=True, _multi=_multi)
        bill = {**history["preparation"], "phase": "prepared", "preparation_history": history}
    elif preexport:
        bill = _preexport_bill(repository, root, run, cancellation_token, _multi=_multi)
    else:
        bill = _source_bill(run)
        _publication_binding(request, before["order"], bill, _multi=_multi)
        _verify_source_bill(repository, request, before["order"], bill, cancellation_token=cancellation_token, _multi=_multi)
    check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    require_unstarted(root, run)
    if _read(root / "order.json") != raw_order or _read(root / "status.json") != raw_status:
        raise ValueError("prepublication lifecycle files changed")
    stage = "postpublication" if postpublication else "preimport" if preimport else "recovery-preexport" if recovery_preexport else "pretraining" if pretraining else "preexport" if preexport else "prepublication"
    if _exhausted and (not _seconds(bill.get("remaining_seconds")) or bill["remaining_seconds"] != 0.
            or not _seconds(bill.get("charged_seconds")) or bill["charged_seconds"] < compiled["timeout_seconds"]):
        raise ValueError("stage exhaustion requires independently proved exhausted cumulative time")
    decision = "exhaustion" if _exhausted else "cancellation"
    report = {"version": f"tpe-{stage}-{decision}-evidence-v1", "run_id": run_id,
            "phase": outcome, "stage": {"pretraining": "before_training", "preexport": "before_export",
                                           "prepublication": "before_publication", "recovery-preexport": "before_recovery_export",
                                           "preimport": "before_import", "postpublication": "after_publication"}[stage],
            "previous_phase": "exported" if stage == "prepublication" else bill["phase"],
            "next_stage_started": False, "bill_sha256": hashlib.sha256(_bytes(bill)).hexdigest(),
            "authority_sha256": hashlib.sha256(_bytes(authorities)).hexdigest(),
            "charged_seconds": bill["charged_seconds"], "remaining_seconds": bill["remaining_seconds"],
            "reserved_epochs": bill["reserved_epochs"], "closure_authorized": False,
            "recovery_authorized": False, "writes_performed": False}
    if _exhausted:
        report["budget_exhausted"] = True
    if closed:
        _closed_cancellation_binding(root, before, authorities, report, stage, _exhausted=_exhausted)
        check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    return report


def _closed_cancellation_binding(root, record, authorities, report, stage, *, _exhausted=False):
    """Bind fresh historical proof to the actual cancellation decision, not status alone."""
    from dsnnml.service.tpe_failure_completion import _final

    decision = "exhaustion" if _exhausted else "cancellation"
    outcome = "failed" if _exhausted else "canceled"
    directory = root / f"tpe-{stage}-{decision}-completion"
    raw_entry, raw_final = _read(directory / "entry.json"), _read(directory / "run.json")
    entry = _decode(raw_entry)
    keys = {"version", "run_id", "before_run", "evidence", "order_sha256", "status_before_sha256",
            "finished_at", "error", "terminal_status"}
    if _exhausted:
        keys.remove("terminal_status")
    if (not isinstance(entry, dict) or set(entry) != keys or entry.get("version") != "tpe-failure-completion-v1"
            or entry.get("run_id") != root.name or entry.get("terminal_status", "failed") != outcome
            or not isinstance(entry.get("before_run"), dict) or entry["before_run"].get("status") != "running"
            or not isinstance(entry.get("finished_at"), str) or not isinstance(entry.get("error"), str)
            or not entry["error"].strip() or len(entry["error"]) > 1024
            or entry.get("order_sha256") != hashlib.sha256(_bytes(record["order"])).hexdigest()):
        raise ValueError("closed cancellation lacks its exact original decision")
    if datetime.fromisoformat(entry["finished_at"]).tzinfo is None:
        raise ValueError("closed cancellation timestamp requires a timezone")
    original = (*authorities[:-1], {"order": record["order"], "run": entry["before_run"]})
    expected = {**report, "authority_sha256": hashlib.sha256(_bytes(original)).hexdigest()}
    if (entry["evidence"] != expected or _final(entry) != record["run"]
            or raw_entry != _bytes(entry) or raw_final != _bytes(record["run"])
            or _read(directory / "entry.json") != raw_entry or _read(directory / "run.json") != raw_final):
        raise ValueError("closed cancellation evidence differs from its committed original proof")


def inspect_multi_training_stage_cancellation(repository, jobs_root, run_id, *, stage, closed=False, cancellation_token=None):
    """Prove a vector training stage gap without inventing a next-worker stop."""
    if stage not in {"preimport", "pretraining"} or type(closed) is not bool:
        raise ValueError("vector training cancellation requires an explicit supported stage and lifecycle")
    if stage == "preimport" and "tpe_delivery_recovery" in repository.get_run_with_order(run_id)["run"]:
        raise ValueError("training-only cancellation cannot close delivery recovery")
    return inspect_multi_stage_cancellation(repository, jobs_root, run_id, stage=stage, closed=closed,
                                            cancellation_token=cancellation_token)


def close_multi_training_stage_cancellation(repository, jobs_root, run_id, *, stage, reason, cancellation_token=None):
    """Trusted-owner cancellation; preserve completed preparation and its costs."""
    if stage not in {"preimport", "pretraining"}:
        raise ValueError("vector training cancellation requires a supported stage")
    if stage == "preimport" and "tpe_delivery_recovery" in repository.get_run(run_id):
        raise ValueError("training-only cancellation cannot close delivery recovery")
    return close_multi_stage_cancellation(repository, jobs_root, run_id, stage=stage, reason=reason,
                                          cancellation_token=cancellation_token)


def _multi_gap_checks():
    return {"preimport": require_import_unstarted, "pretraining": require_training_unstarted,
            "preexport": require_export_unstarted, "recovery-preexport": require_recovery_export_unstarted,
            "prepublication": require_publication_unstarted, "postpublication": require_published_before_completion}


def inspect_multi_stage_cancellation(repository, jobs_root, run_id, *, stage, closed=False, cancellation_token=None):
    """Reprove a specified vector stage gap; no fabricated worker or cost refund."""
    if stage not in _multi_gap_checks() or type(closed) is not bool:
        raise ValueError("vector cancellation requires an explicit supported stage and lifecycle")
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=closed,
        preimport=stage == "preimport", pretraining=stage == "pretraining", preexport=stage == "preexport",
        recovery_preexport=stage == "recovery-preexport", postpublication=stage == "postpublication", _multi=True)


def close_multi_stage_cancellation(repository, jobs_root, run_id, *, stage, reason, cancellation_token=None):
    """Trusted owner closes one proved vector gap with full-ancestry CAS."""
    return _close_multi_gap(repository, jobs_root, run_id, stage=stage, reason=reason,
                             cancellation_token=cancellation_token)


def inspect_multi_stage_exhaustion(repository, jobs_root, run_id, *, stage, closed=False, cancellation_token=None):
    """Prove zero cumulative remainder without inventing a next worker's stop."""
    if stage not in _multi_gap_checks() or type(closed) is not bool:
        raise ValueError("vector exhaustion requires an explicit supported stage and lifecycle")
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=closed,
        preimport=stage == "preimport", pretraining=stage == "pretraining", preexport=stage == "preexport",
        recovery_preexport=stage == "recovery-preexport", postpublication=stage == "postpublication",
        _multi=True, _exhausted=True)


def close_multi_stage_exhaustion(repository, jobs_root, run_id, *, stage, reason, cancellation_token=None):
    """Close a numerically exhausted gap as failed; retain artifacts and every cost."""
    return _close_multi_gap(repository, jobs_root, run_id, stage=stage, reason=reason,
                             cancellation_token=cancellation_token, exhausted=True)


def _close_multi_gap(repository, jobs_root, run_id, *, stage, reason, cancellation_token=None, exhausted=False):
    from dsnnml.service.tpe_failure_completion import _close_failure

    if stage not in _multi_gap_checks():
        raise ValueError("vector stage close requires a supported stage")
    inspector = inspect_multi_stage_exhaustion if exhausted else inspect_multi_stage_cancellation

    def capture(repo, before, *, cancellation_token=None):
        return capture_delivery_authorities(repo, before, cancellation_token=cancellation_token, _contract=MULTI_CONTRACT)

    def running(repo, root, key, *, cancellation_token=None):
        return inspector(repo, root, key, stage=stage, cancellation_token=cancellation_token)

    def closed(repo, root, key, *, cancellation_token=None):
        return inspector(repo, root, key, stage=stage, closed=True,
                                                cancellation_token=cancellation_token)

    def unstarted():
        _multi_gap_checks()[stage](Path(jobs_root).absolute() / run_id, repository.get_run(run_id))

    decision = "exhaustion" if exhausted else "cancellation"
    return _close_failure(repository, jobs_root, run_id, error=reason, cancellation_token=cancellation_token,
        directory_name=f"tpe-{stage}-{decision}-completion", terminal_status="failed" if exhausted else "canceled",
        inspect_running=running, inspect_closed=closed, precommit_check=unstarted, _capture=capture)


def close_prepublication_cancellation(repository, jobs_root, run_id, *, reason, cancellation_token=None):
    """Trusted owner's explicit cancel request; never accept a client proof object.

    The inspection describes cancellation of the Run between stages, not a
    fabricated canceled publication terminal. The export bill remains exported.
    """
    from dsnnml.service.tpe_failure_completion import _close_failure

    selected = "tpe_selection_settlement" in repository.get_run(run_id)

    def check_unstarted():
        require_publication_unstarted(Path(jobs_root).absolute() / run_id, {})
        if selected:
            inspect_prepublication_cancellation(repository, jobs_root, run_id)

    class FinalRecheck:
        def raise_if_requested(self, point):
            if cancellation_token is not None:
                cancellation_token.raise_if_requested(point)
            if point == "tpe_failure_before_commit":
                check_unstarted()

    return _close_failure(repository, jobs_root, run_id, error=reason,
        cancellation_token=FinalRecheck() if selected else cancellation_token,
        directory_name="tpe-prepublication-cancellation-completion", terminal_status="canceled",
        inspect_running=inspect_prepublication_cancellation, inspect_closed=inspect_closed_prepublication_cancellation,
        precommit_check=check_unstarted)


def close_preexport_cancellation(repository, jobs_root, run_id, *, reason, cancellation_token=None):
    """Trusted owner closes completed training before export; no budget refund."""
    from dsnnml.service.tpe_failure_completion import _close_failure

    selected = "tpe_selection_settlement" in repository.get_run_with_order(run_id)["run"]

    def check_unstarted():
        require_export_unstarted(Path(jobs_root).absolute() / run_id, {})
        if selected:
            inspect_preexport_cancellation(repository, jobs_root, run_id, cancellation_token=cancellation_token)

    class FinalRecheck:
        def raise_if_requested(self, point):
            if cancellation_token is not None:
                cancellation_token.raise_if_requested(point)
            if point == "tpe_failure_before_commit":
                check_unstarted()

    return _close_failure(repository, jobs_root, run_id, error=reason,
        cancellation_token=FinalRecheck() if selected else cancellation_token,
        directory_name="tpe-preexport-cancellation-completion", terminal_status="canceled",
        inspect_running=inspect_preexport_cancellation, inspect_closed=inspect_closed_preexport_cancellation,
        precommit_check=check_unstarted)


def close_pretraining_cancellation(repository, jobs_root, run_id, *, reason, cancellation_token=None):
    """Cancel after checkpoint import without inventing a training worker stop."""
    from dsnnml.service.tpe_failure_completion import _close_failure

    def check_unstarted():
        require_training_unstarted(Path(jobs_root).absolute() / run_id)

    return _close_failure(repository, jobs_root, run_id, error=reason, cancellation_token=cancellation_token,
        directory_name="tpe-pretraining-cancellation-completion", terminal_status="canceled",
        inspect_running=inspect_pretraining_cancellation, inspect_closed=inspect_closed_pretraining_cancellation,
        precommit_check=check_unstarted)


def close_recovery_preexport_cancellation(repository, jobs_root, run_id, *, reason, cancellation_token=None):
    """Cancel a completed recovery import without charging an unstarted export."""
    from dsnnml.service.tpe_failure_completion import _close_failure

    def check_unstarted():
        require_recovery_export_unstarted(Path(jobs_root).absolute() / run_id)

    return _close_failure(repository, jobs_root, run_id, error=reason, cancellation_token=cancellation_token,
        directory_name="tpe-recovery-preexport-cancellation-completion", terminal_status="canceled",
        inspect_running=inspect_recovery_preexport_cancellation, inspect_closed=inspect_closed_recovery_preexport_cancellation,
        precommit_check=check_unstarted)


def close_preimport_cancellation(repository, jobs_root, run_id, *, reason, cancellation_token=None):
    """Cancel completed training/recovery verification before checkpoint import."""
    from dsnnml.service.tpe_failure_completion import _close_failure

    def check_unstarted():
        require_import_unstarted(Path(jobs_root).absolute() / run_id)

    return _close_failure(repository, jobs_root, run_id, error=reason, cancellation_token=cancellation_token,
        directory_name="tpe-preimport-cancellation-completion", terminal_status="canceled",
        inspect_running=inspect_preimport_cancellation, inspect_closed=inspect_closed_preimport_cancellation,
        precommit_check=check_unstarted)


def close_postpublication_cancellation(repository, jobs_root, run_id, *, reason, cancellation_token=None):
    """Cancel before Run success wins its CAS; preserve published evidence."""
    from dsnnml.service.tpe_failure_completion import _close_failure

    selected = "tpe_selection_settlement" in repository.get_run(run_id)

    def check_unstarted():
        inspect_postpublication_cancellation(repository, jobs_root, run_id)

    class FinalRecheck:
        def raise_if_requested(self, point):
            if cancellation_token is not None:
                cancellation_token.raise_if_requested(point)
            if point == "tpe_failure_before_commit":
                check_unstarted()

    return _close_failure(repository, jobs_root, run_id, error=reason,
        cancellation_token=FinalRecheck() if selected else cancellation_token,
        directory_name="tpe-postpublication-cancellation-completion", terminal_status="canceled",
        inspect_running=inspect_postpublication_cancellation, inspect_closed=inspect_closed_postpublication_cancellation,
        precommit_check=check_unstarted if selected else None)
