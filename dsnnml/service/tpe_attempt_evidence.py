"""Read-only TPE terminal time/journal pins, never permission to retry.

The trusted caller supplies the expected search identity and Run, independently
of these files. This v1 inspector accepts fresh-attempt accounting only. Missing
terminal evidence needs a future TPE-specific supervisor; zero is not a fallback.
"""

import hashlib
import json
import os
import re
from pathlib import Path

from dsnnml.service.cnn_search_evidence import _regular_file
from dsnnml.service.tpe_journal import MAX_BYTES, TPEProposalJournal, _object
from dsnnml.training.tpe_replay import next_tpe_event


def _read(path):
    with _regular_file(path).open("rb") as stream:
        raw = stream.read(MAX_BYTES + 1)
    if not raw or len(raw) > MAX_BYTES:
        raise ValueError("TPE attempt evidence exceeds byte bounds")
    return raw


def _reject_constant(value):
    raise ValueError("nonfinite TPE attempt JSON value")


def _decode(raw):
    return json.loads(raw, object_pairs_hook=_object, parse_constant=_reject_constant)


def _seconds(value):
    # Compare before float conversion so enormous integers cannot overflow.
    return type(value) in (int, float) and 0 <= value <= 1e308


def inspect_interrupted_tpe_attempt(attempt, expected_identity, source_run_id, *, cancellation_token=None):
    """Pin a journal without inventing terminal time or checkpoint validity."""
    attempt = Path(attempt).absolute()
    if (attempt.name != "tpe" or attempt.parent.name != source_run_id
            or attempt.resolve(strict=True) != attempt):
        raise ValueError("interrupted TPE attempt requires its owned directory")

    def observe():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_interrupted_evidence")
        if os.path.lexists(attempt / "attempt-terminal.json"):
            raise ValueError("interrupted TPE attempt must not have a terminal")
        raw = _read(attempt / "attempt-start.json")
        start = _decode(raw)
        if (not isinstance(start, dict) or set(start) != {"version", "identity", "run_id", "identity_data"}
                or start.get("version") != "tpe-attempt-start-v1" or start.get("identity") != expected_identity
                or start.get("run_id") != source_run_id):
            raise ValueError("interrupted TPE start identity differs")
        data = start["identity_data"]
        if (not isinstance(data, dict) or data.get("contract") != "tpe-cnn-trials-v1"
                or hashlib.sha256(json.dumps(data, sort_keys=True, allow_nan=False).encode()).hexdigest() != expected_identity):
            raise ValueError("interrupted TPE identity preimage differs")
        snapshot = TPEProposalJournal(attempt / "journal", expected_identity).read()
        state = snapshot["state"]
        if state["spec"] != data.get("spec") or state["epoch_budget"]["limit"] != data.get("max_reserved_epochs"):
            raise ValueError("interrupted TPE journal budget differs from start")
        return raw, snapshot

    raw, snapshot = observe()
    if observe() != (raw, snapshot):
        raise ValueError("interrupted TPE evidence changed")
    return {"phase": "interrupted", "start_sha256": hashlib.sha256(raw).hexdigest(),
            "journal_sha256": snapshot["sha256"], "journal_revision": snapshot["state"]["revision"],
            "reserved_epochs": snapshot["state"]["epoch_budget"]["reserved"],
            "checkpoint_verified": False, "recovery_authorized": False}


def inspect_tpe_attempt(attempt, expected_identity, source_run_id, *, cancellation_token=None):
    """Pin one stable terminal observation without loading tensors or writing.

    `recovery_authorized` remains false even when remaining budget is positive.
    Authority/lineage, stopped-worker ownership, data/environment identity and
    numerical checkpoint checks are separate, mandatory future admission gates.
    """
    if (not isinstance(expected_identity, str) or not re.fullmatch(r"[0-9a-f]{64}", expected_identity)
            or not isinstance(source_run_id, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", source_run_id)):
        raise ValueError("trusted TPE search identity and source Run required")
    attempt = Path(attempt).absolute()
    if (attempt.name != "tpe" or attempt.parent.name != source_run_id
            or attempt.resolve(strict=True) != attempt):
        raise ValueError("TPE evidence is outside its owned source Run")

    def check():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_attempt_evidence")

    def observe():
        check()
        first = _read(attempt / "attempt-start.json")
        terminal = _read(attempt / "attempt-terminal.json")
        journal = TPEProposalJournal(attempt / "journal", expected_identity).read()
        check()
        return first, terminal, journal

    try:
        raw_start, raw_terminal, snapshot = observe()
        start, terminal = _decode(raw_start), _decode(raw_terminal)
        if (not isinstance(start, dict) or set(start) != {"version", "identity", "run_id", "identity_data"}
                or start["version"] != "tpe-attempt-start-v1" or start["identity"] != expected_identity
                or start["run_id"] != source_run_id):
            raise ValueError("TPE start identity mismatch")
        identity = start["identity_data"]
        if (not isinstance(identity, dict) or set(identity) != {
                "contract", "search", "spec", "timeout_seconds", "max_reserved_epochs", "implementation"}
                or identity["contract"] != "tpe-cnn-trials-v1"
                or hashlib.sha256(json.dumps(identity, sort_keys=True, allow_nan=False).encode()).hexdigest()
                != expected_identity):
            raise ValueError("TPE search identity preimage mismatch")
        keys = {"version", "identity", "run_id", "phase", "timeout_seconds", "prior_elapsed_seconds",
                "elapsed_seconds_observed", "elapsed_seconds_total", "recovery_authorized",
                "journal_revision", "journal_sha256", "reserved_epochs", "error_type"}
        if (not isinstance(terminal, dict) or set(terminal) != keys
                or terminal["version"] != "tpe-attempt-time-v1" or terminal["identity"] != expected_identity
                or terminal["run_id"] != source_run_id or terminal["recovery_authorized"] is not False):
            raise ValueError("TPE terminal identity or scope mismatch")
        state = snapshot["state"]
        if (type(terminal["journal_revision"]) is not int or terminal["journal_revision"] != state["revision"]
                or terminal["journal_sha256"] != snapshot["sha256"]
                or type(terminal["reserved_epochs"]) is not int
                or terminal["reserved_epochs"] != state["epoch_budget"]["reserved"]
                or type(identity["max_reserved_epochs"]) is not int
                or identity["max_reserved_epochs"] != state["epoch_budget"]["limit"]
                or identity["spec"] != state["spec"]):
            raise ValueError("TPE terminal journal or epoch budget pin mismatch")
        prior, observed, total, limit = (terminal["prior_elapsed_seconds"], terminal["elapsed_seconds_observed"],
                                       terminal["elapsed_seconds_total"], terminal["timeout_seconds"])
        if (not all(_seconds(value) for value in (prior, observed, total, limit))
                or prior != 0 or total != prior + observed or not 1 <= limit <= 3600
                or type(identity["timeout_seconds"]) not in (int, float) or limit != identity["timeout_seconds"]):
            raise ValueError("invalid TPE fresh-attempt time accounting")
        phase, error = terminal["phase"], terminal["error_type"]
        if phase not in {"trials_completed", "failed", "canceled"}:
            raise ValueError("TPE attempt is not terminal")
        replay = next_tpe_event(state["spec"], state["history"], cancellation_token=cancellation_token)
        if phase == "trials_completed":
            if error is not None or replay["status"] != "complete" or total >= limit:
                raise ValueError("TPE completed phase differs from history or time budget")
        elif not isinstance(error, str) or not error or len(error) > 128:
            raise ValueError("TPE failed attempt requires an error type")
        if observe() != (raw_start, raw_terminal, snapshot):
            raise ValueError("TPE evidence changed during observation")
        return {"evidence_status": "verified", "recovery_authorized": False, "source_run_id": source_run_id,
                "identity": expected_identity, "phase": phase,
                "start_sha256": hashlib.sha256(raw_start).hexdigest(),
                "terminal_sha256": hashlib.sha256(raw_terminal).hexdigest(), "journal_sha256": snapshot["sha256"],
                "charged_seconds": total, "remaining_seconds": max(0., limit - total),
                "reserved_epochs": terminal["reserved_epochs"],
                "remaining_epochs": state["epoch_budget"]["limit"] - terminal["reserved_epochs"],
                "time_budget_exhausted": total >= limit, "terminal_timeout_error": error == "TimeoutError",
                "epoch_budget_fully_reserved": state["epoch_budget"]["limit"] == terminal["reserved_epochs"],
                "pending_checks": ["direct_failed_run_authority", "stopped_worker_ownership",
                                   "current_search_identity", "checkpoint_import_and_numerical_restore",
                                   "retry_budget_reservation"]}
    except TimeoutError:
        raise
    except (OSError, UnicodeError, KeyError, TypeError, OverflowError, RecursionError) as error:
        raise ValueError("TPE attempt evidence is unreadable or invalid") from error
