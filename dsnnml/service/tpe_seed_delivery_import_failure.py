"""Reprove a stopped synchronous delivery import; never reuse partial targets."""

import copy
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
from dsnnml.service.tpe_seed_authority import capture_seeded_retry_chain
from dsnnml.service.tpe_seed_delivery_recovery import _numerical, inspect_delivery_recovery_source
from dsnnml.service.tpe_seed_delivery_source import RECOVERY_FIELD

_DIRECTORY = "seeded-tpe-delivery-import-failure-completion"


@reuse_seeded_evidence
def inspect_delivery_import_failure(repository, jobs_root, run_id, *, cancellation_token=None, _closed=False):
    """Verify committed failure, source completion and cumulative cost, read-only."""
    root = Path(jobs_root).absolute()
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before["run"]
    source_id = run.get("source_job_id")
    actual = capture_seeded_retry_chain(repository, root, source_id, run_id,
        cancellation_token=cancellation_token, _closed_status="failed" if _closed else None)
    original = run
    paths = [root / run_id / "seeded-tpe-delivery-recovery.json"]
    raws = [_read(paths[0])]
    if _closed:
        paths += [root / run_id / _DIRECTORY / name for name in ("entry.json", "run.json")]
        raws += [_read(path) for path in paths[-2:]]
        entry = _decode(raws[1])
        keys = {"version", "run_id", "before_run", "evidence", "order_sha256",
                "status_before_sha256", "finished_at", "error"}
        if (not isinstance(entry, dict) or set(entry) != keys
                or entry["version"] != "tpe-failure-completion-v1" or entry["run_id"] != run_id
                or not isinstance(entry["before_run"], dict) or entry["before_run"].get("status") != "running"
                or not isinstance(entry["evidence"], dict) or entry["order_sha256"] != _digest(before["order"])
                or not isinstance(entry["status_before_sha256"], str)
                or not re.fullmatch(r"[0-9a-f]{64}", entry["status_before_sha256"])
                or not isinstance(entry["error"], str) or not entry["error"].strip() or len(entry["error"]) > 1024
                or not isinstance(entry["finished_at"], str)
                or datetime.fromisoformat(entry["finished_at"]).tzinfo is None
                or _final(entry) != run or raws[2] != _bytes(run)
                or entry["evidence"].get("authority_sha256") != _digest(
                    [*actual[:-1], {**before, "run": entry["before_run"]}])):
            raise ValueError("closed delivery import differs from committed intent")
        original = entry["before_run"]
    terminal = run.get(RECOVERY_FIELD)
    if (actual[-1] != before or {k for k in run if k.startswith("tpe_")} != {RECOVERY_FIELD}
            or not isinstance(terminal, dict) or terminal.get("phase") != "import_failed"):
        raise ValueError("delivery import failure requires a committed training-free terminal")
    receipt = _decode(raws[0])
    if (not isinstance(receipt, dict) or set(receipt) != {"authorities", "terminal"}
            or receipt["terminal"] != terminal or not isinstance(receipt["authorities"], list)
            or len(receipt["authorities"]) != len(actual) or receipt["authorities"][:-1] != actual[:-1]):
        raise ValueError("delivery import failure receipt or ancestry differs")
    claimed = receipt["authorities"][-1]
    claim = dict(version="seeded-tpe-delivery-recovery-v1", phase="preparing", run_id=run_id,
                 source_run_id=source_id, training_performed=False, recovery_authorized=False)
    if (not isinstance(claimed, dict) or not isinstance(claimed.get("run"), dict)
            or claimed.get("order") != before["order"] or claimed["run"].get(RECOVERY_FIELD) != claim
            or {**claimed["run"], RECOVERY_FIELD: terminal} != original):
        raise ValueError("delivery import failure owner differs")
    elapsed, error_type = terminal.get("preparation_elapsed_seconds"), terminal.get("error_type")
    if (not _seconds(elapsed) or not isinstance(error_type, str) or not 1 <= len(error_type) <= 256
            or error_type == "CancellationRequested"):
        raise ValueError("delivery import failure time or error is invalid")
    observed = inspect_delivery_recovery_source(repository, root, source_id, cancellation_token=cancellation_token)
    numerical_source = observed.get("numerical_source_run_id", source_id)
    _numerical(before["order"], root, numerical_source, observed["reserved_epochs"], cancellation_token)
    expected = {**claim, "phase": "import_failed", "source": observed, "numerical_source_run_id": numerical_source,
                "error_type": error_type, "preparation_elapsed_seconds": elapsed,
                "charged_seconds": observed["charged_seconds"] + elapsed,
                "remaining_seconds": max(0., observed["remaining_seconds"] - elapsed),
                "reserved_epochs": observed["reserved_epochs"]}
    if terminal != expected:
        raise ValueError("delivery import failure cumulative budget differs")
    if (inspect_delivery_recovery_source(repository, root, source_id, cancellation_token=cancellation_token) != observed
            or [_read(path) for path in paths] != raws
            or capture_seeded_retry_chain(repository, root, source_id, run_id,
                cancellation_token=cancellation_token, _closed_status="failed" if _closed else None) != actual):
        raise ValueError("delivery import failure evidence changed")
    evidence = dict(version="seeded-tpe-delivery-import-failure-evidence-v1", phase="import_failed", run_id=run_id,
                    authority_sha256=_digest(actual), receipt_sha256=_digest(receipt), source_run_id=source_id,
                    numerical_source_run_id=numerical_source, charged_seconds=terminal["charged_seconds"],
                    remaining_seconds=terminal["remaining_seconds"], reserved_epochs=terminal["reserved_epochs"],
                    training_performed=False, recovery_authorized=False, partial_import_reuse_authorized=False)
    if _closed and {k: v for k, v in evidence.items() if k != "authority_sha256"} != {
            k: v for k, v in entry["evidence"].items() if k != "authority_sha256"}:
        raise ValueError("closed delivery import evidence differs")
    return evidence


def close_delivery_import_failure(repository, jobs_root, run_id, *, error, cancellation_token=None):
    """Close only synchronously stopped, committed, independently re-proven imports."""
    return _close_failure(repository, jobs_root, run_id, error=error, cancellation_token=cancellation_token,
        directory_name=_DIRECTORY, inspect_running=inspect_delivery_import_failure,
        inspect_closed=partial(inspect_delivery_import_failure, _closed=True),
        _capture=partial(capture_delivery_authorities, _contract=SEEDED_CONTRACT))
