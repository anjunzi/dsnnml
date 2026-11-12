"""Close proven root training failures using the existing database-first owner."""

import copy
import os
import re
from datetime import datetime
from functools import partial
from pathlib import Path

from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_failure_completion import _close_failure, _digest, _final
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT, prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_retry_plan import open_seeded_search
from dsnnml.service.tpe_supervision import inspect_seeded_tpe_stopped

_capture = partial(capture_delivery_authorities, _contract=SEEDED_CONTRACT)


def _inspect(repository, jobs_root, run_id, *, cancellation_token=None, closed=False, outcome="failed",
             interrupted=False):
    if outcome not in {"failed", "canceled"} or (interrupted and outcome != "failed"):
        raise ValueError("unsupported seeded training outcome")
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("seeded_root_failure_entry")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    authorities = _capture(repository, before, cancellation_token=token)
    run = before["run"]
    if (len(authorities) != 1 or run.get("status") != (outcome if closed else "running")
            or run.get("job_id") != run_id or any(k.startswith("tpe_") for k in run)):
        raise ValueError("seeded failure requires original training-only root")
    root = Path(jobs_root).absolute() / run_id
    if root.resolve(strict=True) != root:
        raise ValueError("seeded failure workspace redirected")
    terminal_path = root / "tpe/root-terminal.json"
    if interrupted and os.path.lexists(terminal_path):
        raise ValueError("interrupted root cannot replace an existing terminal")
    paths = [root / name for name in ("order.json", "status.json", "tpe-root-authority.json")]
    if not interrupted:
        paths.append(terminal_path)
    raw = [_read(p) for p in paths]
    frozen = _decode(raw[2])
    expected = copy.deepcopy(before)
    if closed:
        directory = "seeded-tpe-root-cancellation-completion" if outcome == "canceled" else "seeded-tpe-root-failure-completion"
        if interrupted:
            directory = "seeded-tpe-root-interruption-completion"
        entry = _decode(_read(root / directory / "entry.json"))
        expected["run"] = entry["before_run"]
        from dsnnml.service.tpe_failure_completion import _final
        if _final(entry) != run:
            raise ValueError("seeded closed failure differs from original intent")
    if (_decode(raw[0]) != before["order"] or _decode(raw[1]) != run or frozen != expected
            or frozen["run"].get("status") != "running"):
        raise ValueError("seeded failure frozen authority or replicas differ")
    compiled = prepare_seeded_tpe_order(before["order"], root, run_id)
    context = compiled["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    stopped = inspect_seeded_tpe_stopped(request, before["order"])
    search = open_seeded_search(compiled)
    def observe_search():
        # No journal means unknown training progress, never zero consumed epochs.
        # A present but incomplete/redirected journal must fail its existing reader.
        return search.read() if not interrupted or os.path.lexists(root / "tpe") else None

    snapshot = observe_search()
    terminal = None if interrupted else _decode(raw[3])
    if interrupted and stopped["exitcode"] == 0 and not stopped["timed_out"]:
        raise ValueError("interrupted root requires abnormal owned stop")
    keys = {"version", "run_id", "phase", "identity", "journal_sha256", "reserved_epochs",
            "elapsed_seconds", "error_type", "delivery_performed"}
    if not interrupted and (not isinstance(terminal, dict) or set(terminal) != keys
            or terminal["version"] != "seeded-tpe-root-terminal-v1" or terminal["run_id"] != run_id
            or terminal["phase"] != outcome or terminal["identity"] != search._storage.identity
            or terminal["journal_sha256"] != snapshot["sha256"]
            or type(terminal["reserved_epochs"]) is not int
            or terminal["reserved_epochs"] != snapshot["reserved_epochs"]
            or not isinstance(terminal["error_type"], str) or not terminal["error_type"]
            or terminal["delivery_performed"] is not False or not _seconds(terminal["elapsed_seconds"])
            or terminal["elapsed_seconds"] > stopped["elapsed_seconds_upper_bound"]):
        raise ValueError("seeded failed terminal differs from journal or owned stop")
    if (_capture(repository, before, cancellation_token=token) != authorities
            or [_read(p) for p in paths] != raw or observe_search() != snapshot
            or (interrupted and os.path.lexists(terminal_path))
            or inspect_seeded_tpe_stopped(request, before["order"]) != stopped):
        raise ValueError("seeded failed source changed during inspection")
    token.raise_if_requested("seeded_root_failure_return")
    return dict(version="seeded-tpe-root-failure-evidence-v1", run_id=run_id,
                phase="interrupted" if interrupted else outcome,
                authority_sha256=_digest(authorities), bill_sha256=_digest([terminal, stopped, snapshot]),
                charged_seconds=stopped["elapsed_seconds_upper_bound"],
                reserved_epochs=snapshot["reserved_epochs"] if snapshot is not None else None, closure_authorized=False,
                recovery_authorized=False, writes_performed=False)


def inspect_closed_seeded_retry_source(repository, jobs_root, run_id, *, cancellation_token=None):
    """Observe a fully closed training-only root, never repair or grant retry.

    Numerical recovery, data authorization and cumulative budget reservation
    remain separate requirements. Missing-terminal interruptions, cancellation,
    delivery failures and later generations are not accepted by this entry.
    """
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("seeded_retry_closed_source_entry")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    authorities = _capture(repository, before, cancellation_token=token)
    if len(authorities) != 1 or before["run"].get("status") != "failed":
        raise ValueError("seeded retry source requires a closed failed root")
    root = Path(jobs_root).absolute() / run_id
    directory = root / "seeded-tpe-root-failure-completion"
    paths = [directory / "entry.json", directory / "run.json", root / "status.json"]
    raw = [_read(path) for path in paths]
    entry = _decode(raw[0])
    keys = {"version", "run_id", "before_run", "evidence", "order_sha256",
            "status_before_sha256", "finished_at", "error"}
    if (not isinstance(entry, dict) or set(entry) != keys
            or entry["version"] != "tpe-failure-completion-v1" or entry["run_id"] != run_id
            or not isinstance(entry["before_run"], dict) or entry["before_run"].get("status") != "running"
            or not isinstance(entry["evidence"], dict) or entry["evidence"].get("phase") != "failed"
            or entry["order_sha256"] != _digest(before["order"])
            or not isinstance(entry["status_before_sha256"], str)
            or not re.fullmatch(r"[0-9a-f]{64}", entry["status_before_sha256"])
            or not isinstance(entry["error"], str) or not entry["error"].strip() or len(entry["error"]) > 1024
            or not isinstance(entry["finished_at"], str)
            or datetime.fromisoformat(entry["finished_at"]).tzinfo is None
            or _final(entry) != before["run"] or raw[1] != _bytes(before["run"])
            or _decode(raw[2]) != before["run"]):
        raise ValueError("seeded retry source closure differs from committed Run")
    original = ({"order": before["order"], "run": entry["before_run"]},)
    if entry["evidence"].get("authority_sha256") != _digest(original):
        raise ValueError("seeded retry source closure authority differs")
    proved = _inspect(repository, jobs_root, run_id, cancellation_token=token, closed=True)
    if {k: v for k, v in proved.items() if k != "authority_sha256"} != {
            k: v for k, v in entry["evidence"].items() if k != "authority_sha256"}:
        raise ValueError("seeded retry source stopped evidence differs from closure")
    if (repository.get_run_with_order(run_id) != before or [_read(path) for path in paths] != raw):
        raise ValueError("seeded retry source changed during inspection")
    token.raise_if_requested("seeded_retry_closed_source_return")
    return dict(version="seeded-tpe-closed-retry-source-v1", run_id=run_id,
                authority_sha256=_digest(authorities), closure_sha256=_digest(entry),
                evidence=proved, writes_performed=False, recovery_authorized=False)


def close_seeded_root_training_failure(repository, jobs_root, run_id, *, error, cancellation_token=None):
    """Close training only; retry still independently proves numerical progress and budgets."""
    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=cancellation_token,
        directory_name="seeded-tpe-root-failure-completion", inspect_running=_inspect,
        inspect_closed=partial(_inspect, closed=True), _capture=_capture)


def close_seeded_root_training_cancellation(repository, jobs_root, run_id, *, reason, cancellation_token=None):
    """Close only an observed canceled terminal; a cancel request alone is insufficient."""
    return _close_failure(repository, jobs_root, run_id, error=reason, cancellation_token=cancellation_token,
        directory_name="seeded-tpe-root-cancellation-completion",
        inspect_running=partial(_inspect, outcome="canceled"),
        inspect_closed=partial(_inspect, closed=True, outcome="canceled"),
        terminal_status="canceled", _capture=_capture)


def close_seeded_root_training_interruption(repository, jobs_root, run_id, *, error, cancellation_token=None):
    """Close an abnormal owned exit without inventing a missing terminal or checkpoint."""
    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=cancellation_token,
        directory_name="seeded-tpe-root-interruption-completion",
        inspect_running=partial(_inspect, interrupted=True),
        inspect_closed=partial(_inspect, closed=True, interrupted=True), _capture=_capture)
