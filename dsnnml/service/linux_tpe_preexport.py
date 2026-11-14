"""Stopped Linux owner after completed child training, before export starts.

Keep original training and any completed selection bills, including abnormal
training stops. A later Run must verify/import and deliver without training.
"""

import hashlib
import os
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
    selected = run.get("tpe_delivery_reservation")
    return (run.get("internal_execution_contract") == CONTRACT and bool(run.get("source_job_id"))
            and isinstance(bill, dict) and bill.get("phase") in {"trials_completed", "committed_interrupted"}
            and ("tpe_delivery_reservation" not in run or
                 isinstance(selected, dict) and selected.get("phase") == "reserved" and bill.get("phase") == "trials_completed")
            and not any(key in run for key in ("tpe_delivery_recovery",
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


def inspect_committed_training_handoff(root, binding):
    """Original owner-loss stop before any response, not a deleted success reply."""
    from dsnnml.service.linux_tpe_binding import _digest as binding_digest
    from dsnnml.service.linux_tpe_reconcile import _training_handoff

    if not sys.platform.startswith("linux") or binding.get("version") != "tpe-retry-supervision-v1":
        raise ValueError("committed interruption requires original Linux scalar training supervision")
    proof = _training_handoff(root, binding)
    stopped = proof[-1][2]
    response_path = root / ".linux-tpe-stages" / binding_digest(binding) / "response.json"
    if stopped["response_sha256"] is not None or stopped["tree"]["exitcode"] == 0 or os.path.lexists(response_path):
        raise ValueError("committed interruption cannot replace an existing or successful response")
    paths = (root / "tpe/retry-start.json", root / "tpe/retry-terminal.json")
    raw = [_read(path) for path in paths]
    terminal = _decode(raw[1])
    if type(terminal) is not dict or terminal.get("phase") != "trials_completed" or terminal.get("error_type") is not None:
        raise ValueError("committed interruption lacks its original successful terminal")
    if (_training_handoff(root, binding) != proof or [_read(path) for path in paths] != raw
            or os.path.lexists(response_path)):
        raise ValueError("committed interruption original evidence changed")
    return proof, None, [hashlib.sha256(value).hexdigest() for value in raw]


def reconcile_preexport_interruption(repository, jobs_root, run_id):
    """Settle committed training once; retain returned/interrupted stop semantics."""
    from dsnnml.service import linux_tpe_process as process
    from dsnnml.service.linux_tpe_binding import _digest as binding_digest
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
            or any(key.startswith("tpe_") and key not in {FIELD, SUCCESS, BILL, "tpe_delivery_reservation"} for key in run)
            or ("tpe_delivery_reservation" in run and not completed_training_gap(run))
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
    interrupted = process._json(root / ".linux-tpe-stages" / binding_digest(binding) / "stopped.json").get("reason") == "owner_lost"
    handoff = inspect_committed_training_handoff if interrupted else _completed_handoff
    original = handoff(root, binding)
    token = DurableTPECancellation(repository, jobs_root, run_id)

    def recheck():
        if token.is_requested:
            raise ValueError("preexport cancellation requires its separate lifecycle")
        require_export_unstarted(root, run)
        if "tpe_delivery_reservation" in run:
            _source(repository, jobs_root, run_id, None, closed=False)
        if repository.get_run_with_order(run_id) != before or handoff(root, binding) != original:
            raise ValueError("successful training changed before settlement commit")

    recheck()
    settle_retry_supervision(repository, request, before["order"], prepared,
                             committed_interrupted=interrupted, _precommit_check=recheck)
    return close_preexport_failure(repository, jobs_root, run_id,
        error="Linux original owner exited after completed training, before delivery")[0]


def _source(repository, jobs_root, run_id, token, *, closed):
    """Read stopped committed results for failure closure, never ordinary export."""
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_delivery_reservation import _delivery_source
    from dsnnml.service.tpe_order_contract import prepare_tpe_order
    from dsnnml.service.tpe_retry_supervision import (
        inspect_committed_interrupted_retry,
        load_retry_prepared,
    )

    before = repository.get_run_with_order(run_id)
    run = before["run"]
    if run[BILL].get("phase") != "committed_interrupted":
        spec, report = _delivery_source(repository, jobs_root, run_id, token, _historical=closed)
        if "tpe_delivery_reservation" in run:
            from dsnnml.service.tpe_stage_cancellation import _preexport_bill

            report = _preexport_bill(repository, Path(jobs_root).absolute() / run_id, run, token)
        return spec, report
    root = Path(jobs_root).absolute() / run_id
    raw_order, raw_status = _read(root / "order.json"), _read(root / "status.json")
    replica = _decode(raw_status)
    keys = ("job_id", "order_id", "status", "device", "source_job_id", "root_job_id", "attempt",
            "internal_execution_contract", "delivery_options")
    if (_decode(raw_order) != before["order"] or type(replica) is not dict
            or any(replica.get(key) != run.get(key) for key in keys)
            or run.get("delivery_options") != before["order"].get("delivery_options", {})):
        raise ValueError("committed interruption order or status replica differs")
    spec = prepare_tpe_order(before["order"], root, run_id)
    context = spec["context"]
    context.cancellation_token = token
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    prepared = load_retry_prepared(repository, request, before["order"])
    report = inspect_committed_interrupted_retry(repository, request, before["order"], prepared, cancellation_token=token)
    if (run[BILL] != {**report, "settlement_performed": True}
            or repository.get_run_with_order(run_id) != before
            or _read(root / "order.json") != raw_order or _read(root / "status.json") != raw_status):
        raise ValueError("committed interruption source or cumulative bill changed")
    return spec, report


def _inspect(repository, jobs_root, run_id, *, cancellation_token, closed):
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_delivery_preparation_supervision import _closed_stage_status
    from dsnnml.service.tpe_retry_preparation_supervision import SUCCESS
    from dsnnml.service.tpe_retry_reservation import FIELD
    from dsnnml.service.tpe_retry_supervision import _retry_binding, load_retry_prepared
    from dsnnml.service.tpe_stage_cancellation import require_export_unstarted

    before = repository.get_run_with_order(run_id)
    run = before["run"]
    if (not sys.platform.startswith("linux") or not completed_training_gap(run)
            or run.get("status") != ("failed" if closed else "running") or run.get("device") != "cpu"
            or any(key.startswith("tpe_") and key not in {FIELD, SUCCESS, BILL, "tpe_delivery_reservation"} for key in run)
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
    spec, bill = _source(repository, jobs_root, run_id, cancellation_token, closed=closed)
    context = spec["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    prepared = load_retry_prepared(repository, request, before["order"])
    _, binding = _retry_binding(request, before["order"], prepared)

    def handoff():
        reader = inspect_committed_training_handoff if bill["phase"] == "committed_interrupted" else _completed_handoff
        return reader(root, binding)

    proof = handoff()
    effective = run["tpe_delivery_reservation"] if "tpe_delivery_reservation" in run else run[BILL]
    evidence = {"version": "linux-tpe-preexport-failure-v1", "run_id": run_id, "stage": "preexport",
                "phase": "failed", "authority_sha256": _digest(authorities), "bill_sha256": _digest(effective),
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
            or _source(repository, jobs_root, run_id, cancellation_token, closed=closed)[1] != bill):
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
