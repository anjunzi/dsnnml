"""Reprove committed preparation failures; no closure, import or retry grant."""

import copy
import math
import re
from datetime import datetime
from functools import partial
from pathlib import Path

from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_failure_completion import _close_failure, _digest, _final
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT
from dsnnml.service.tpe_seed_audit import reuse_seeded_evidence
from dsnnml.service.tpe_seed_authority import SEED_RETRY_FIELD, capture_seeded_retry_chain
from dsnnml.service.tpe_seed_completion import _FrozenCompletionReader
from dsnnml.service.tpe_seed_preparation import _stable
from dsnnml.service.tpe_seed_retry_plan import plan_seeded_retry


@reuse_seeded_evidence
def inspect_seeded_preparation_failure(repository, jobs_root, run_id, *, cancellation_token=None, _closed=False):
    """Verify owner terminal, ancestry and original source without trusting partial imports.

    A failed data/source revalidation is not recoverable merely because an error
    was recorded. Unknown preparing states and uncommitted receipts are rejected.
    """
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before["run"]
    source_id = run.get("source_job_id")
    actual = capture_seeded_retry_chain(repository, jobs_root, source_id, run_id,
        cancellation_token=cancellation_token, _closed_status="failed" if _closed else None)
    original = run
    if _closed:
        entry_path = Path(jobs_root).absolute() / run_id / "seeded-tpe-preparation-failure-completion/entry.json"
        entry_raw = _read(entry_path)
        entry = _decode(entry_raw)
        final_path = entry_path.parent / "run.json"
        final_raw = _read(final_path)
        keys = {"version", "run_id", "before_run", "evidence", "order_sha256",
                "status_before_sha256", "finished_at", "error"}
        if (not isinstance(entry, dict) or set(entry) != keys
                or entry["version"] != "tpe-failure-completion-v1" or entry["run_id"] != run_id
                or not isinstance(entry["before_run"], dict) or entry["before_run"].get("status") != "running"
                or not isinstance(entry["evidence"], dict)
                or entry["order_sha256"] != _digest(before["order"])
                or not isinstance(entry["status_before_sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", entry["status_before_sha256"])
                or not isinstance(entry["error"], str) or not entry["error"].strip() or len(entry["error"]) > 1024
                or not isinstance(entry["finished_at"], str)
                or datetime.fromisoformat(entry["finished_at"]).tzinfo is None
                or _final(entry) != run or final_raw != _bytes(run)):
            raise ValueError("closed preparation failure differs from committed intent")
        original = entry["before_run"]
        if entry["evidence"]["authority_sha256"] != _digest([*actual[:-1], {**before, "run": original}]):
            raise ValueError("closed preparation failure ancestry differs")
    terminal = run.get(SEED_RETRY_FIELD)
    if (actual[-1] != before or {k for k in run if k.startswith("tpe_")} != {SEED_RETRY_FIELD}
            or not isinstance(terminal, dict) or terminal.get("phase") != "preparation_failed"):
        raise ValueError("preparation failure requires a committed training-free terminal")
    path = Path(jobs_root).absolute() / run_id / "seeded-tpe-preparation-terminal.json"
    raw = _read(path)
    receipt = _decode(raw)
    if (not isinstance(receipt, dict) or set(receipt) != {
            "version", "authorities", "terminal", "recovery_authorized"}
            or receipt["version"] != "seeded-tpe-preparation-terminal-v1"
            or receipt["recovery_authorized"] is not False or receipt["terminal"] != terminal):
        raise ValueError("preparation failure receipt differs from repository")
    frozen = receipt["authorities"]
    if (not isinstance(frozen, list) or len(frozen) != len(actual)
            or frozen[:-1] != actual[:-1] or frozen[-1].get("order") != before["order"]):
        raise ValueError("preparation failure ancestry differs")
    claimed_run = frozen[-1].get("run", {})
    claim = claimed_run.get(SEED_RETRY_FIELD)
    if (not isinstance(claim, dict) or claim.get("phase") != "preparing"
            or {**claimed_run, SEED_RETRY_FIELD: terminal} != original):
        raise ValueError("preparation failure owner claim differs")
    elapsed = terminal.get("preparation_elapsed_seconds")
    if (not _seconds(elapsed) or not all(_seconds(claim.get(k)) for k in ("charged_seconds", "remaining_seconds"))
            or not isinstance(terminal.get("error_type"), str) or not 1 <= len(terminal["error_type"]) <= 256
            or terminal["error_type"] == "CancellationRequested"):
        raise ValueError("preparation failure time or error is invalid")
    expected = {**claim, "phase": "preparation_failed", "error_type": terminal["error_type"],
                "preparation_elapsed_seconds": elapsed,
                "charged_seconds": claim["charged_seconds"] + elapsed,
                "remaining_seconds": max(0., claim["remaining_seconds"] - elapsed)}
    if terminal != expected:
        raise ValueError("preparation failure cumulative accounting differs")
    view = copy.deepcopy(frozen)
    if _closed:
        view[-1]["run"]["status"] = "failed"
    reader = _FrozenCompletionReader(repository, actual, view, cancellation_token)
    fresh = plan_seeded_retry(reader, jobs_root, source_id, run_id,
        cancellation_token=cancellation_token, _verification_claim=claim, _closed_status="failed" if _closed else None)
    limit = fresh["authority"]["charged_seconds"] + fresh["authority"]["remaining_seconds"]
    if (_stable(fresh) != _stable(claim.get("plan", {}))
            or type(claim.get("reserved_epochs")) is not int
            or claim["reserved_epochs"] != fresh["cost"]["planned_reserved_epochs"]
            or not _seconds(claim.get("verification_elapsed_seconds"))
            or not math.isclose(claim["charged_seconds"], fresh["authority"]["charged_seconds"]
                                + claim["verification_elapsed_seconds"], abs_tol=1e-9)
            or not math.isclose(claim["charged_seconds"] + claim["remaining_seconds"], limit, abs_tol=1e-9)):
        raise ValueError("preparation failure source plan or budget differs")
    if (_read(path) != raw or capture_seeded_retry_chain(repository, jobs_root, source_id, run_id,
            cancellation_token=cancellation_token, _closed_status="failed" if _closed else None) != actual
            or (_closed and (_read(entry_path) != entry_raw or _read(final_path) != final_raw))):
        raise ValueError("preparation failure evidence changed during inspection")
    evidence = dict(version="seeded-tpe-preparation-failure-evidence-v1", run_id=run_id, phase="preparation_failed",
                source_run_id=source_id, authority_sha256=_digest(actual), receipt_sha256=_digest(receipt),
                numerical_source_run_id=fresh["authority"]["stopped"].get("numerical_source_run_id", source_id),
                inherited_replay_reserved_epochs=terminal["reserved_epochs"] - fresh["cost"]["prior_reserved_epochs"],
                charged_seconds=terminal["charged_seconds"], remaining_seconds=terminal["remaining_seconds"],
                reserved_epochs=terminal["reserved_epochs"], recovery_authorized=False, writes_performed=False,
                partial_import_reuse_authorized=False)
    if _closed and {k: v for k, v in evidence.items() if k != "authority_sha256"} != {
            k: v for k, v in entry["evidence"].items() if k != "authority_sha256"}:
        raise ValueError("closed preparation evidence differs from original completion")
    return evidence


def close_seeded_preparation_failure(repository, jobs_root, run_id, *, error, cancellation_token=None):
    """Close only re-proven committed preparation failure; never grant reuse."""
    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=cancellation_token,
        directory_name="seeded-tpe-preparation-failure-completion",
        inspect_running=inspect_seeded_preparation_failure,
        inspect_closed=partial(inspect_seeded_preparation_failure, _closed=True),
        _capture=partial(capture_delivery_authorities, _contract=SEEDED_CONTRACT))
