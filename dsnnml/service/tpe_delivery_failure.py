"""Reprove settled selected-export/publication failure before owning Run close."""

import copy
import hashlib
from pathlib import Path

from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_delivery_preparation_supervision import (
    _closed_stage_status,
    _paths,
    inspect_closed_delivery_preparation,
    inspect_closed_multi_delivery_preparation,
    inspect_delivery_preparation_settlement,
    inspect_multi_delivery_preparation_settlement,
)
from dsnnml.service.tpe_delivery_recovery_supervision import (
    inspect_multi_recovery_export_settlement,
    inspect_recovery_export_settlement,
)
from dsnnml.service.tpe_export_supervision import (
    inspect_export_settlement,
    inspect_interrupted_export,
    inspect_multi_export_settlement,
    inspect_multi_interrupted_export,
    inspect_multi_uncommitted_export,
    inspect_uncommitted_export,
)
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)
from dsnnml.service.tpe_publication import (
    inspect_multi_publication_settlement,
    inspect_publication_settlement,
)


def inspect_delivery_failure(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=False)


def inspect_closed_delivery_failure(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=True)


def inspect_delivery_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    """Revalidate a selected-export cancellation before owning close."""
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=False, outcome="canceled")


def inspect_closed_delivery_cancellation(repository, jobs_root, run_id, *, cancellation_token=None):
    """Revalidate actual canceled export history without reopening training."""
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=True, outcome="canceled")


def inspect_multi_delivery_failure(repository, jobs_root, run_id, *, canceled=False, closed=False,
                                  cancellation_token=None):
    """Reprove vector settled delivery failure, not a recovery permit."""
    if type(canceled) is not bool or type(closed) is not bool:
        raise ValueError("multi delivery failure requires boolean lifecycle flags")
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token,
                    closed=closed, outcome="canceled" if canceled else "failed", _multi=True)


def _inspect(repository, jobs_root, run_id, *, cancellation_token, closed, outcome="failed", _multi=False):
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    if (run.get("job_id") != run_id or run.get("status") != (outcome if closed else "running")
            or run.get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT) or "tpe_completion" in run):
        raise ValueError("delivery failure requires its actual selected-delivery lifecycle")
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                               _contract=MULTI_CONTRACT if _multi else CONTRACT)
    recovery = "tpe_delivery_recovery" in run
    # Training children use the ordinary export ledger; its inspector revalidates
    # the complete cumulative training proof. A delivery-only child instead uses
    # its own recovery ledger below. Run depth alone does not select that ledger.
    if recovery and (len(authorities) < 2 or not isinstance(run["tpe_delivery_recovery"], dict)
                     or any(key in run for key in ("tpe_export_settlement", "tpe_delivery_reservation"))):
        raise ValueError("delivery recovery failure requires a registered retry")
    root = Path(jobs_root).absolute() / run_id
    if root.resolve(strict=True) != root:
        raise ValueError("delivery failure workspace redirected")
    raw_order, raw_status = _read(root / "order.json"), _read(root / "status.json")
    replica = _decode(raw_status)
    keys = ("job_id", "order_id", "status", "device", "source_job_id", "root_job_id", "attempt",
            "internal_execution_contract", "delivery_options")
    if (_decode(raw_order) != before["order"] or not isinstance(replica, dict)
            or any(replica.get(key) != run.get(key) for key in keys)):
        raise ValueError("delivery failure order or lifecycle replica differs")
    if closed:
        _closed_stage_status(root, before, status=outcome)
    publication = "tpe_publication" in run or "tpe_publication_settlement" in run
    preparation = recovery and not publication and "tpe_recovery_export_settlement" not in run and (
        run["tpe_delivery_recovery"].get("phase") in {"verifying", "verification_failed", "preparing", "preparation_failed"})
    field = ("tpe_publication_settlement" if publication else "tpe_preparation_settlement" if preparation else
             "tpe_recovery_export_settlement" if recovery else "tpe_export_settlement")
    bill = run.get(field)
    if not isinstance(bill, dict) or bill.get("settlement_performed") is not True:
        raise ValueError("delivery failure lacks its latest protected settlement")
    context = (prepare_multi_tpe_order if _multi else prepare_tpe_order)(before["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    phase = bill.get("phase")
    if _multi and outcome == "failed" and phase == "canceled":
        raise ValueError("canceled multi delivery requires its canceled lifecycle")
    preparation_cancel = preparation and phase == "failed" and bill.get("error_type") == "CancellationRequested"
    uncommitted_cancel = (not _multi and not recovery and not publication and "tpe_selection_settlement" in run
                          and phase == "commit_uncertain" and bill.get("terminal_phase") == "canceled")
    if outcome == "failed" and uncommitted_cancel:
        raise ValueError("uncommitted canceled export requires its canceled lifecycle")
    if outcome == "failed" and preparation_cancel:
        raise ValueError("canceled preparation requires its separate canceled lifecycle")
    if outcome == "canceled" and not (preparation_cancel or uncommitted_cancel) and (preparation or phase != "canceled"):
        raise ValueError("delivery cancellation requires a canceled export or publication bill")
    stage = "publication" if publication else "export"
    if preparation:
        stage = bill.get("stage")
        if stage not in {"verification", "preparation"} or phase not in {"failed", "interrupted"}:
            raise ValueError("delivery preparation failure has an unsupported stage or outcome")
        if closed:
            report = (inspect_closed_multi_delivery_preparation if _multi else inspect_closed_delivery_preparation)(
                repository, request, before["order"],
                cancellation_token=cancellation_token, _closed_status=outcome)
        else:
            baseline = _decode(_read(_paths(root, stage)[0]))
            report = (inspect_multi_delivery_preparation_settlement if _multi else inspect_delivery_preparation_settlement)(
                repository, request, before["order"], baseline,
                stage=stage, mode=phase, cancellation_token=cancellation_token)
    elif publication:
        mode = {"failed": "failed", "canceled": "canceled", "interrupted": "interrupted", "commit_uncertain": "uncommitted"}.get(phase)
        if mode is None:
            raise ValueError("published delivery is not failed publication")
        report = (inspect_multi_publication_settlement if _multi else inspect_publication_settlement)(
            repository, request, before["order"], mode=mode, cancellation_token=cancellation_token)
    elif recovery:
        mode = {"failed": "complete", "canceled": "complete", "interrupted": "interrupted", "commit_uncertain": "uncommitted"}.get(phase)
        if mode is None:
            raise ValueError("completed recovery export is not failed delivery")
        report = (inspect_multi_recovery_export_settlement if _multi else inspect_recovery_export_settlement)(repository, request, before["order"], mode=mode,
                                                    cancellation_token=cancellation_token)
    else:
        inspectors = ({"failed": inspect_multi_export_settlement, "canceled": inspect_multi_export_settlement,
                       "interrupted": inspect_multi_interrupted_export, "commit_uncertain": inspect_multi_uncommitted_export}
                      if _multi else
                      {"failed": inspect_export_settlement, "canceled": inspect_export_settlement,
                       "interrupted": inspect_interrupted_export, "commit_uncertain": inspect_uncommitted_export})
        inspector = inspectors.get(phase)
        if inspector is None:
            raise ValueError("completed export is not failed delivery")
        report = inspector(repository, request, before["order"], cancellation_token=cancellation_token)
    if _bytes({**report, "settlement_performed": True}) != _bytes(bill):
        raise ValueError("delivery failure differs from actual stopped evidence")
    check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    if _read(root / "order.json") != raw_order or _read(root / "status.json") != raw_status:
        raise ValueError("delivery failure lifecycle files changed")
    version = "tpe-delivery-cancellation-evidence-v1" if outcome == "canceled" else "tpe-delivery-failure-evidence-v1"
    return {"version": version, "run_id": run_id,
            "stage": stage, "phase": "canceled" if preparation_cancel or uncommitted_cancel else phase, "bill_field": field,
            "bill_sha256": hashlib.sha256(_bytes(bill)).hexdigest(),
            "authority_sha256": hashlib.sha256(_bytes(authorities)).hexdigest(),
            "charged_seconds": report["charged_seconds"], "remaining_seconds": report["remaining_seconds"],
            "reserved_epochs": report["reserved_epochs"], "closure_authorized": False,
            "recovery_authorized": False, "writes_performed": False}
