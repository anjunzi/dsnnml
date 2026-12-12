"""Original successful export followed by owner loss before publication.

Keep the successful export ledger. Closing an unfinished Run is not publishing,
dispatching recovery, or changing the original worker result into a failure.
"""

import hashlib
import os
import sys
from datetime import datetime
from pathlib import Path

from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import CONTRACT

DIRECTORY = "tpe-postexport-failure-completion"


def _handoff(root, record):
    """Prove the original stopped service and exact successful stage prefix."""
    from dsnnml.service.linux_tpe_binding import _digest
    from dsnnml.service.linux_tpe_reconcile import _training_handoff
    from dsnnml.service.node_runner import NodeExecutionResult
    from dsnnml.service.tpe_export_supervision import _export_binding
    from dsnnml.service.tpe_selection_supervision import _request_for
    from dsnnml.service.tpe_stage_cancellation import require_publication_unstarted

    run = record["run"]
    selected = run.get("tpe_selection_settlement")
    if (not sys.platform.startswith("linux") or root.resolve(strict=True) != root
            or run.get("job_id") != root.name or run.get("device") != "cpu"
            or run.get("status") not in {"running", "failed"} or run.get("internal_execution_contract") != CONTRACT
            or type(selected) is not dict or selected.get("phase") != "selected"
            or selected.get("settlement_performed") is not True
            or any(key in run for key in ("tpe_delivery_recovery", "tpe_recovery_export_settlement", "tpe_finalization"))
            or os.path.lexists(root / "cancel-request.json")):
        raise ValueError("postexport takeover requires uncanceled selected scalar delivery")
    require_publication_unstarted(root, run)
    paths = (root / "tpe-export-reserved.json", root / "tpe-delivery/terminal.json")
    raw = [_read(path) for path in paths]
    reserved, terminal = [_decode(value) for value in raw]
    request = _request_for(root, record["order"])
    _, binding = _export_binding(request, record["order"], reserved)
    prefix = (("tpe-retry-verification-exit.json", "tpe-retry-preparation-exit.json", "tpe-retry-supervised-exit.json")
              if run.get("source_job_id") else ("tpe-supervised-exit.json",))
    names = (*prefix, "tpe-selection-exit.json", "tpe-export-supervised-exit.json")
    proof = _training_handoff(root, binding, names=names, _sealed=True)
    response_path = root / ".linux-tpe-stages" / _digest(binding) / "response.json"
    response_raw = _read(response_path)
    response = _decode(response_raw)
    if (binding.get("version") != "tpe-selection-export-supervision-v1"
            or type(terminal) is not dict or terminal.get("phase") != "exported"
            or terminal.get("error_type") is not None
            or run.get("tpe_delivery_reservation") != {**reserved, **terminal}
            or type(response) is not dict or set(response) != {"schema_version", "request_id", "status", "result"}
            or response["schema_version"] != "1.0" or response["request_id"] != binding["request_id"]
            or response["status"] != "succeeded"
            or NodeExecutionResult.from_transport_dict(response["result"]).outputs != terminal):
        raise ValueError("postexport takeover lacks its original matching successful response")
    require_publication_unstarted(root, run)
    if (os.path.lexists(root / "cancel-request.json") or [_read(path) for path in paths] != raw
            or _read(response_path) != response_raw
            or _training_handoff(root, binding, names=names, _sealed=True) != proof):
        raise ValueError("successful export handoff changed during inspection")
    return {"prefix": proof, "reserved_sha256": hashlib.sha256(raw[0]).hexdigest(),
            "terminal_sha256": hashlib.sha256(raw[1]).hexdigest(), "response_sha256": hashlib.sha256(response_raw).hexdigest()}


def _evidence(root, authorities, bill, handoff):
    from dsnnml.service.tpe_failure_completion import _digest

    if (type(bill) is not dict or bill.get("phase") != "exported" or bill.get("terminal_phase") != "exported"
            or bill.get("settlement_performed") is not True or bill.get("publication_authorized") is not False):
        raise ValueError("postexport gap requires its actual successful export bill")
    return {"version": "linux-tpe-postexport-gap-v1", "run_id": root.name,
            "stage": "before_publication", "phase": "failed", "previous_phase": "exported",
            "next_stage_started": False, "bill_sha256": _digest(bill), "handoff_sha256": _digest(handoff),
            "authority_sha256": _digest(authorities),
            **{key: bill[key] for key in ("charged_seconds", "remaining_seconds", "reserved_epochs")},
            "recovery_authorized": False, "publication_authorized": False, "writes_performed": False}


def inspect_postexport_closure(root, record, authorities, *, _pending_replica=False):
    """Bind actual closed history; the caller must separately reprove all cost."""
    from dsnnml.service.tpe_failure_completion import _digest, _final

    run = record["run"]
    directory = root / DIRECTORY
    paths = (directory / "entry.json", directory / "run.json", root / "status.json")
    raw = [_read(path) for path in paths]
    entry = _decode(raw[0])
    keys = {"version", "run_id", "before_run", "evidence", "order_sha256", "status_before_sha256", "finished_at", "error"}
    if (directory.resolve(strict=True) != directory or run.get("status") != "failed"
            or not authorities or authorities[-1] != record or type(entry) is not dict or set(entry) != keys
            or entry["version"] != "tpe-failure-completion-v1" or entry["run_id"] != root.name
            or type(entry["before_run"]) is not dict or entry["before_run"].get("status") != "running"
            or type(entry["error"]) is not str or not entry["error"].strip() or type(entry["finished_at"]) is not str
            or entry["order_sha256"] != _digest(record["order"])
            or type(entry["status_before_sha256"]) is not str or len(entry["status_before_sha256"]) != 64
            or any(char not in "0123456789abcdef" for char in entry["status_before_sha256"])
            or _final(entry) != run or raw[0] != _bytes(entry) or raw[1] != _bytes(run)
            or type(_pending_replica) is not bool
            or (raw[2] != raw[1] and not (_pending_replica
                and hashlib.sha256(raw[2]).hexdigest() == entry["status_before_sha256"]))):
        raise ValueError("postexport history lacks its exact committed lifecycle")
    original = (*authorities[:-1], {"order": record["order"], "run": entry["before_run"]})
    handoff = _handoff(root, record)
    if (datetime.fromisoformat(entry["finished_at"]).tzinfo is None
            or entry["evidence"] != _evidence(root, original, run.get("tpe_export_settlement"), handoff)
            or [_read(path) for path in paths] != raw):
        raise ValueError("postexport closure differs from original successful export")
    return entry


def _inspect(repository, jobs_root, run_id, *, closed, cancellation_token=None, _pending_replica=False):
    from dsnnml.service.tpe_export_supervision import inspect_export_settlement
    from dsnnml.service.tpe_selection_supervision import _request_for

    before = repository.get_run_with_order(run_id)
    if before["run"].get("status") != ("failed" if closed else "running"):
        raise ValueError("postexport gap requires its actual lifecycle")
    root = Path(jobs_root).absolute() / run_id
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token)
    handoff = _handoff(root, before)
    entry = inspect_postexport_closure(root, before, authorities, _pending_replica=_pending_replica) if closed else None
    bill = {**inspect_export_settlement(repository, _request_for(root, before["order"]), before["order"],
                                       cancellation_token=cancellation_token), "settlement_performed": True}
    if bill != before["run"].get("tpe_export_settlement"):
        raise ValueError("postexport failure cannot infer or replace its export bill")
    evidence = _evidence(root, authorities, bill, handoff)
    check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    if (_handoff(root, before) != handoff
            or closed and inspect_postexport_closure(root, before, authorities, _pending_replica=_pending_replica) != entry):
        raise ValueError("postexport evidence changed during full inspection")
    return evidence


def inspect_postexport_gap(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, closed=False, cancellation_token=cancellation_token)


def inspect_closed_postexport_gap(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, closed=True, cancellation_token=cancellation_token)


def close_postexport_gap(repository, jobs_root, run_id, *, error, cancellation_token=None):
    from dsnnml.service.tpe_failure_completion import _close_failure

    def repair_check():
        # Read the ACTUAL committed Run and its pinned old status bytes. Never
        # fabricate a running repository view or rewrite files to pass history.
        return _inspect(repository, jobs_root, run_id, closed=True,
                        cancellation_token=cancellation_token, _pending_replica=True)

    if repository.get_run_with_order(run_id)["run"].get("status") == "failed":
        repair_check()

    class FinalRecheck:
        def raise_if_requested(self, point):
            if cancellation_token is not None:
                cancellation_token.raise_if_requested(point)
            if point == "tpe_failure_before_commit":
                inspect_postexport_gap(repository, jobs_root, run_id, cancellation_token=cancellation_token)
            if point == "tpe_failure_before_status_replace":
                repair_check()

    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=FinalRecheck(),
        directory_name=DIRECTORY, inspect_running=inspect_postexport_gap, inspect_closed=inspect_closed_postexport_gap,
        precommit_check=lambda: inspect_postexport_gap(repository, jobs_root, run_id, cancellation_token=cancellation_token))


def reconcile_postexport_gap(repository, jobs_root, run_id):
    from dsnnml.service.tpe_export_supervision import settle_export_supervision
    from dsnnml.service.tpe_selection_supervision import _request_for

    before = repository.get_run_with_order(run_id)
    if before["run"].get("status") != "running":
        raise ValueError("postexport takeover requires its running original Run")
    root = Path(jobs_root).absolute() / run_id
    original = _handoff(root, before)

    class OriginalOwnerStopped:
        def raise_if_requested(self, point):
            if point in {"tpe_before_export_settlement", "tpe_failure_close_entry", "tpe_failure_before_commit",
                         "tpe_failure_before_snapshot_repair", "tpe_failure_before_status_replace"}:
                if _handoff(root, repository.get_run_with_order(run_id)) != original:
                    raise ValueError("postexport original stopped evidence changed")

    token = OriginalOwnerStopped()
    settle_export_supervision(repository, _request_for(root, before["order"]), before["order"], cancellation_token=token)
    path = root / DIRECTORY / "entry.json"
    error = (_decode(_read(path))["error"] if os.path.lexists(path)
             else "Linux original owner exited after successful export, before publication")
    return close_postexport_gap(repository, jobs_root, run_id, error=error, cancellation_token=token)[0]
