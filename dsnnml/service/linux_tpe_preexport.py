"""Stopped Linux owner after settled child training, before any delivery claim.

The training bill remains successful. Only the outer Run failed; a later Run
must verify/import the completed candidate and deliver it without training.
"""

import hashlib
import sys
from pathlib import Path

from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_cancellation import DurableTPECancellation
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_failure_completion import _close_failure, _digest, _final
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import CONTRACT

DIRECTORY = "tpe-preexport-failure-completion"
BILL = "tpe_supervised_settlement"


def completed_training_gap(run):
    """Routing hint only. It neither proves a stop nor authorizes recovery."""
    bill = run.get(BILL)
    return (run.get("internal_execution_contract") == CONTRACT and bool(run.get("source_job_id"))
            and isinstance(bill, dict) and bill.get("phase") == "trials_completed"
            and not any(key in run for key in ("tpe_delivery_reservation", "tpe_delivery_recovery",
                        "tpe_export_settlement", "tpe_publication", "tpe_publication_settlement")))


def _completed_handoff(root, binding):
    """One original successful response and committed terminal, never a stop guess."""
    from dsnnml.service import linux_tpe_process as process
    from dsnnml.service.linux_tpe_binding import _digest as binding_digest
    from dsnnml.service.linux_tpe_reconcile import _training_handoff
    from dsnnml.service.node_runner import NodeExecutionResult

    proof = _training_handoff(root, binding, _sealed=True)
    paths = (root / "tpe/retry-start.json", root / "tpe/retry-terminal.json")
    raw = [_read(path) for path in paths]
    terminal = _decode(raw[1])
    response = process._json(root / ".linux-tpe-stages" / binding_digest(binding) / "response.json",
                             16 * 1024 * 1024)
    if (type(response) is not dict or set(response) != {"schema_version", "request_id", "status", "result"}
            or response["schema_version"] != "1.0" or response["request_id"] != binding["request_id"]
            or response["status"] != "succeeded" or type(terminal) is not dict
            or terminal.get("phase") != "trials_completed"
            or NodeExecutionResult.from_transport_dict(response["result"]).outputs != terminal):
        raise ValueError("preexport handoff lacks the original matching successful response")
    if _training_handoff(root, binding, _sealed=True) != proof or [_read(path) for path in paths] != raw:
        raise ValueError("successful training handoff changed during inspection")
    return proof, response, [hashlib.sha256(value).hexdigest() for value in raw]


def reconcile_preexport_interruption(repository, jobs_root, run_id):
    """Settle a returned successful worker once, then close only its failed owner."""
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_order_contract import prepare_tpe_order
    from dsnnml.service.tpe_retry_preparation_supervision import SUCCESS
    from dsnnml.service.tpe_retry_reservation import FIELD
    from dsnnml.service.tpe_retry_supervision import (
        _retry_binding,
        load_retry_prepared,
        settle_retry_supervision,
    )
    from dsnnml.service.tpe_stage_cancellation import require_export_unstarted

    before = repository.get_run_with_order(run_id)
    run = before["run"]
    if (not sys.platform.startswith("linux") or run.get("status") != "running" or run.get("device") != "cpu"
            or run.get("internal_execution_contract") != CONTRACT or not run.get("source_job_id")
            or any(key.startswith("tpe_") and key not in {FIELD, SUCCESS, BILL} for key in run)
            or run.get(FIELD, {}).get("phase") != "trials_completed"):
        raise ValueError("preexport takeover requires successful child training before delivery")
    root = Path(jobs_root).absolute() / run_id
    if root.resolve(strict=True) != root:
        raise ValueError("preexport takeover workspace is redirected")
    require_export_unstarted(root, run)
    context = prepare_tpe_order(before["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    prepared = load_retry_prepared(repository, request, before["order"])
    _, binding = _retry_binding(request, before["order"], prepared)
    original = _completed_handoff(root, binding)
    token = DurableTPECancellation(repository, jobs_root, run_id)

    def recheck():
        if token.is_requested:
            raise ValueError("preexport cancellation requires its separate lifecycle")
        require_export_unstarted(root, run)
        if repository.get_run_with_order(run_id) != before or _completed_handoff(root, binding) != original:
            raise ValueError("successful training changed before settlement commit")

    recheck()
    settle_retry_supervision(repository, request, before["order"], prepared, _precommit_check=recheck)
    return close_preexport_failure(repository, jobs_root, run_id,
        error="Linux original owner exited after completed training, before delivery")[0]


def _inspect(repository, jobs_root, run_id, *, cancellation_token, closed):
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_delivery_preparation_supervision import _closed_stage_status
    from dsnnml.service.tpe_delivery_reservation import _delivery_source
    from dsnnml.service.tpe_retry_preparation_supervision import SUCCESS
    from dsnnml.service.tpe_retry_reservation import FIELD
    from dsnnml.service.tpe_retry_supervision import _retry_binding, load_retry_prepared
    from dsnnml.service.tpe_stage_cancellation import require_export_unstarted

    before = repository.get_run_with_order(run_id)
    run = before["run"]
    if (not sys.platform.startswith("linux") or not completed_training_gap(run)
            or run.get("status") != ("failed" if closed else "running") or run.get("device") != "cpu"
            or any(key.startswith("tpe_") and key not in {FIELD, SUCCESS, BILL} for key in run)
            or run.get(FIELD, {}).get("phase") != "trials_completed"):
        raise ValueError("preexport failure requires a settled Linux child before delivery")
    root = Path(jobs_root).absolute() / run_id
    if root.resolve(strict=True) != root:
        raise ValueError("preexport workspace is redirected")
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token)
    token = DurableTPECancellation(repository, jobs_root, run_id)

    def unstarted():
        if token.is_requested:
            raise ValueError("preexport cancellation requires its separate lifecycle")
        require_export_unstarted(root, run)

    unstarted()
    spec, bill = _delivery_source(repository, jobs_root, run_id, cancellation_token, _historical=closed)
    context = spec["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    prepared = load_retry_prepared(repository, request, before["order"])
    _, binding = _retry_binding(request, before["order"], prepared)

    def handoff():
        return _completed_handoff(root, binding)

    proof = handoff()
    evidence = {"version": "linux-tpe-preexport-failure-v1", "run_id": run_id, "stage": "preexport",
                "phase": "failed", "authority_sha256": _digest(authorities), "bill_sha256": _digest(run[BILL]),
                "handoff_sha256": _digest(proof), "charged_seconds": bill["charged_seconds"],
                "remaining_seconds": bill["remaining_seconds"], "reserved_epochs": bill["reserved_epochs"],
                "recovery_authorized": False, "training_performed": False}
    paths, raw = (), []
    if closed:
        paths = (root / DIRECTORY / "entry.json", root / DIRECTORY / "run.json")
        raw = [_read(path) for path in paths]
        entry = _decode(raw[0])
        if (type(entry) is not dict or set(entry) != {"version", "run_id", "before_run", "evidence", "order_sha256",
                                                   "status_before_sha256", "finished_at", "error"}
                or entry["version"] != "tpe-failure-completion-v1" or entry["run_id"] != run_id
                or type(entry["before_run"]) is not dict or entry["before_run"].get("status") != "running"
                or type(entry["evidence"]) is not dict or _final(entry) != run or raw[1] != _bytes(run)
                or entry["order_sha256"] != _digest(before["order"])
                or entry["evidence"].get("authority_sha256") != _digest(
                    (*authorities[:-1], {"order": before["order"], "run": entry["before_run"]}))
                or {k: v for k, v in evidence.items() if k != "authority_sha256"} != {
                    k: v for k, v in entry["evidence"].items() if k != "authority_sha256"}):
            raise ValueError("preexport source lacks its original committed closure")
        _closed_stage_status(root, before)
    check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    unstarted()
    if (handoff() != proof or [_read(path) for path in paths] != raw
            or _delivery_source(repository, jobs_root, run_id, cancellation_token, _historical=closed)[1] != bill):
        raise ValueError("preexport stopped evidence changed during inspection")
    return evidence


def inspect_preexport_failure(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=False)


def inspect_closed_preexport_failure(repository, jobs_root, run_id, *, cancellation_token=None):
    return _inspect(repository, jobs_root, run_id, cancellation_token=cancellation_token, closed=True)


def close_preexport_failure(repository, jobs_root, run_id, *, error, cancellation_token=None):
    def recheck():
        inspect_preexport_failure(repository, jobs_root, run_id, cancellation_token=cancellation_token)

    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=cancellation_token,
        directory_name=DIRECTORY, inspect_running=inspect_preexport_failure,
        inspect_closed=inspect_closed_preexport_failure, precommit_check=recheck)
