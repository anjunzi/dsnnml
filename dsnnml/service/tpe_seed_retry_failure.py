"""Close proven seeded training failure/cancel/interruption, never admit retry."""

import copy
import re
from datetime import datetime
from functools import partial
from pathlib import Path

from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_failure_completion import _close_failure, _digest, _final
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT, prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_audit import reuse_seeded_evidence
from dsnnml.service.tpe_seed_authority import SEED_RETRY_FIELD
from dsnnml.service.tpe_seed_retry_plan import open_seeded_search
from dsnnml.service.tpe_seed_retry_supervision import inspect_seeded_retry_stopped
from dsnnml.service.tpe_seed_settlement import SETTLEMENT_FIELD, settle_seeded_retry

_capture = partial(capture_delivery_authorities, _contract=SEEDED_CONTRACT)


def _directory(outcome):
    name = {"canceled": "cancellation", "failed": "failure", "interrupted": "interruption"}[outcome]
    return "seeded-tpe-retry-" + name + "-completion"


def _inspect(repository, jobs_root, run_id, *, outcome, closed=False, cancellation_token=None):
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    authorities = _capture(repository, before, cancellation_token=cancellation_token)
    run = before["run"]
    status = "failed" if outcome == "interrupted" else outcome
    if (outcome not in {"failed", "canceled", "interrupted"} or len(authorities) < 2
            or run["status"] != (status if closed else "running")
            or any(k.startswith("tpe_") for k in authorities[0]["run"])
            or {k for k in run if k.startswith("tpe_")} != {SEED_RETRY_FIELD, SETTLEMENT_FIELD}):
        raise ValueError("seeded retry close requires settled training-only ancestry")
    root = Path(jobs_root).absolute() / run_id
    paths = [root / "order.json", root / "status.json", root / "seeded-tpe-retry-prepared.json"]
    raws = [_read(path) for path in paths]
    if _decode(raws[0]) != before["order"]:
        raise ValueError("seeded retry close order differs")
    bill = run[SETTLEMENT_FIELD]
    expected = {"execution_canceled"} if outcome == "canceled" else {"execution_failed"}
    if outcome == "interrupted":
        expected = {"preclaim_stopped", "execution_interrupted"}
    if not isinstance(bill, dict) or bill.get("phase") not in expected:
        raise ValueError("seeded retry close requires matching supervised settlement")
    if closed:
        entry_path = root / _directory(outcome) / "entry.json"
        entry_raw = _read(entry_path)
        entry = _decode(entry_raw)
        if _final(entry) != run or _decode(raws[1]) != run:
            raise ValueError("seeded closed retry differs from completion intent")
        original = (*authorities[:-1], {"order": before["order"], "run": entry["before_run"]})
        if entry["evidence"]["authority_sha256"] != _digest(original):
            raise ValueError("seeded closed retry ancestry differs")
    compiled = prepare_seeded_tpe_order(before["order"], root, run_id)
    context = compiled["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    if outcome == "interrupted":
        stopped = inspect_seeded_retry_stopped(request, before["order"], _decode(raws[2]))
        if stopped["exitcode"] == 0 and not stopped["timed_out"]:
            raise ValueError("seeded interruption close requires an abnormal supervised stop")
    report = settle_seeded_retry(repository, request, before["order"], _decode(raws[2]),
        cancellation_token=cancellation_token, interrupted=outcome == "interrupted",
        _read_only=True, _closed_status=status if closed else None)
    if (report != bill or _capture(repository, before, cancellation_token=cancellation_token) != authorities
            or [_read(path) for path in paths] != raws
            or (closed and _read(entry_path) != entry_raw)):
        raise ValueError("seeded retry failure evidence changed")
    return dict(version="seeded-tpe-retry-failure-evidence-v1", run_id=run_id, phase=outcome,
        authority_sha256=_digest(authorities), bill_sha256=_digest(bill),
        charged_seconds=bill["charged_seconds"], remaining_seconds=bill["remaining_seconds"],
        reserved_epochs=bill["reserved_epochs"], closure_authorized=False, recovery_authorized=False,
        writes_performed=False)


def close_seeded_retry_training(repository, jobs_root, run_id, *, outcome, error, cancellation_token=None):
    """Close committed outcomes or revalidated abnormal stops, never unknown stops."""
    if outcome not in {"failed", "canceled", "interrupted"}:
        raise ValueError("unsupported seeded retry close outcome")
    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=cancellation_token,
        directory_name=_directory(outcome), inspect_running=partial(_inspect, outcome=outcome),
        inspect_closed=partial(_inspect, outcome=outcome, closed=True),
        terminal_status="failed" if outcome == "interrupted" else outcome, _capture=_capture)


@reuse_seeded_evidence
def inspect_closed_seeded_training_source(repository, jobs_root, run_id, *, cancellation_token=None):
    """Reprove a closed child and expose its carried cost, never grant admission.

    Each earlier training child is recursively re-proven by the numerical
    settlement verifier. Cancelled/delivery sources remain excluded.
    """
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    authorities = _capture(repository, before, cancellation_token=cancellation_token)
    run = before["run"]
    if run.get("status") != "failed" or len(authorities) < 2:
        raise ValueError("closed seeded training source requires a failed training child")
    bill = run.get(SETTLEMENT_FIELD)
    phase = bill.get("phase") if isinstance(bill, dict) else None
    outcome = {"execution_failed": "failed", "preclaim_stopped": "interrupted",
               "execution_interrupted": "interrupted"}.get(phase)
    if outcome is None:
        raise ValueError("closed seeded training source has unsupported settlement")
    root = Path(jobs_root).absolute() / run_id
    paths = [root / _directory(outcome) / name for name in ("entry.json", "run.json")]
    paths.append(root / "status.json")
    raw = [_read(path) for path in paths]
    entry = _decode(raw[0])
    keys = {"version", "run_id", "before_run", "evidence", "order_sha256",
            "status_before_sha256", "finished_at", "error"}
    if (not isinstance(entry, dict) or set(entry) != keys
            or entry["version"] != "tpe-failure-completion-v1" or entry["run_id"] != run_id
            or not isinstance(entry["before_run"], dict) or entry["before_run"].get("status") != "running"
            or not isinstance(entry["evidence"], dict) or entry["evidence"].get("phase") != outcome
            or entry["order_sha256"] != _digest(before["order"])
            or not isinstance(entry["status_before_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", entry["status_before_sha256"])
            or not isinstance(entry["error"], str) or not entry["error"].strip() or len(entry["error"]) > 1024
            or not isinstance(entry["finished_at"], str)
            or datetime.fromisoformat(entry["finished_at"]).tzinfo is None
            or _final(entry) != run or raw[1] != _bytes(run) or _decode(raw[2]) != run):
        raise ValueError("closed seeded training source differs from completion")
    proved = _inspect(repository, jobs_root, run_id, outcome=outcome, closed=True,
                      cancellation_token=cancellation_token)
    if {k: v for k, v in proved.items() if k != "authority_sha256"} != {
            k: v for k, v in entry["evidence"].items() if k != "authority_sha256"}:
        raise ValueError("closed seeded training evidence differs from completion")
    compiled = prepare_seeded_tpe_order(before["order"], root, run_id)
    search = open_seeded_search(compiled)
    snapshot = search.read()
    carried = bill["reserved_epochs"] - snapshot["reserved_epochs"]
    if (type(carried) is not int or carried < 0
            or carried != run[SEED_RETRY_FIELD]["plan"]["cost"]["replay_reserved_epochs"]):
        raise ValueError("closed seeded training replay reserve differs from journal")
    if (_capture(repository, before, cancellation_token=cancellation_token) != authorities
            or [_read(path) for path in paths] != raw or search.read() != snapshot):
        raise ValueError("closed seeded training source changed during inspection")
    return dict(version="seeded-tpe-closed-training-source-v1", run_id=run_id,
                authority_sha256=_digest(authorities), closure_sha256=_digest(entry), evidence=proved,
                charged_seconds=bill["charged_seconds"], remaining_seconds=bill["remaining_seconds"],
                reserved_epochs=bill["reserved_epochs"], journal_sha256=snapshot["sha256"],
                inherited_replay_reserved_epochs=carried, recovery_authorized=False, writes_performed=False)
