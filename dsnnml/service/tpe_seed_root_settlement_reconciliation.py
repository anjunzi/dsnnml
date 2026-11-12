"""One-shot bookkeeping close of a proved stopped pending settlement."""

import copy
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dsnnml.service.tpe_attempt_evidence import _read, _seconds
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_seed_completion import _digest, _FrozenCompletionReader, _limit_deadline
from dsnnml.service.tpe_seed_root_completion_verification import ROOT_VERIFICATION_FIELD
from dsnnml.service.tpe_seed_root_finalization_inspection import _final_files
from dsnnml.service.tpe_seed_root_finalization_settlement import (
    ROOT_FINALIZATION_SETTLEMENT_FIELD,
    _start,
)
from dsnnml.service.tpe_seed_root_finalization_supervision import _evidence_paths
from dsnnml.service.tpe_seed_root_settlement_supervision import (
    _evidence_paths as _paths,
)
from dsnnml.service.tpe_seed_root_settlement_supervision import (
    inspect_preclaim_root_settlement_stopped,
    inspect_stopped_pending_root_settlement,
)


def _eligible(run):
    if not isinstance(run, dict) or run.get("status") != "running":
        return False
    if ROOT_FINALIZATION_SETTLEMENT_FIELD not in run:
        return True
    claim = run[ROOT_FINALIZATION_SETTLEMENT_FIELD]
    return isinstance(claim, dict) and claim.get("phase") == "settling"


def _inspect_source(repository, jobs_root, run_id, token):
    current = repository.get_run_with_order(run_id)
    inspect = (inspect_preclaim_root_settlement_stopped if ROOT_FINALIZATION_SETTLEMENT_FIELD not in current["run"]
               else inspect_stopped_pending_root_settlement)
    return inspect(repository, jobs_root, run_id, cancellation_token=token)


def _report(run_id, before, observed, elapsed, finished):
    prior = observed["observation"] if observed.get("phase") == "preclaim_stopped" else observed["pending"]["observation"]
    stopped_cost = observed["settlement_elapsed_seconds_upper_bound"]
    return dict(version="seeded-tpe-root-settlement-reconciliation-v1", phase="reconciled", run_id=run_id,
                before_run=copy.deepcopy(before), observation=copy.deepcopy(observed), finished_at=finished,
                status="canceled" if prior["phase"] == "canceled" else "failed",
                stopped_settlement_elapsed_seconds_upper_bound=stopped_cost,
                reconciliation_elapsed_seconds=elapsed,
                charged_seconds=prior["charged_seconds"] + stopped_cost + elapsed,
                remaining_seconds=max(0., prior["remaining_seconds"] - stopped_cost - elapsed),
                reserved_epochs=prior["reserved_epochs"], time_scope="through_precommit_reconciliation_check",
                settlement_performed=True, recovery_authorized=False, run_success_authorized=False)


def _closed(report):
    return {**copy.deepcopy(report["before_run"]), "status": report["status"],
            "finished_at": report["finished_at"], "error": "Stopped root settlement reconciled",
            ROOT_FINALIZATION_SETTLEMENT_FIELD: copy.deepcopy(report)}


def _claim(run_id, before, observation_sha256):
    return dict(version="seeded-tpe-root-settlement-reconciliation-v1", phase="reconciling", run_id=run_id,
                before_run=copy.deepcopy(before), observation_sha256=observation_sha256,
                recovery_authorized=False, run_success_authorized=False)


def inspect_pending_root_reconciliation(repository, jobs_root, run_id, *, cancellation_token=None):
    """Reprove a consumed coordination claim without asserting its owner stopped."""
    token, current = _start(repository, run_id, cancellation_token)
    claim = current["run"].get(ROOT_FINALIZATION_SETTLEMENT_FIELD)
    before = claim.get("before_run") if isinstance(claim, dict) else None
    if not _eligible(before):
        raise ValueError("pending root reconciliation source invalid")
    expected = _claim(run_id, before, claim.get("observation_sha256"))
    if (_bytes(claim) != _bytes(expected)
            or _bytes(current["run"]) != _bytes({**before, ROOT_FINALIZATION_SETTLEMENT_FIELD: expected})):
        raise ValueError("pending root reconciliation claim differs")
    _limit_deadline(token, before, bill_field=ROOT_VERIFICATION_FIELD)
    source = {"order": current["order"], "run": before}
    reader = _FrozenCompletionReader(repository, [current], [source], token)
    observed = _inspect_source(reader, jobs_root, run_id, token)
    if claim["observation_sha256"] != _digest(observed):
        raise ValueError("pending root reconciliation observation changed")
    reader.get_run_with_order(run_id)
    token.raise_if_requested("pending_root_reconciliation_return")
    return dict(version="seeded-tpe-root-pending-reconciliation-inspection-v1", run_id=run_id,
                phase="reconciling", authority_sha256=_digest(current), observation=copy.deepcopy(observed),
                owner_liveness="unproven", reconciliation_elapsed_seconds=None,
                settlement_performed=False, recovery_authorized=False, run_success_authorized=False)


def load_reconciled_root_settlement(repository, jobs_root, run_id, *, cancellation_token=None):
    """Reconstruct the closed Run and reprove its saved pending owner and stop."""
    token, current = _start(repository, run_id, cancellation_token)
    report = current["run"].get(ROOT_FINALIZATION_SETTLEMENT_FIELD)
    if not isinstance(report, dict) or report.get("phase") != "reconciled":
        raise ValueError("root settlement lacks committed reconciliation")
    before, observed = report.get("before_run"), report.get("observation")
    elapsed = report.get("reconciliation_elapsed_seconds")
    if not _eligible(before) or not isinstance(observed, dict) or not _seconds(elapsed):
        raise ValueError("root settlement reconciliation source invalid")
    _limit_deadline(token, before, bill_field=ROOT_VERIFICATION_FIELD)
    try:
        finished = datetime.fromisoformat(report["finished_at"])
        expected = _report(run_id, before, observed, elapsed, report["finished_at"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("root settlement reconciliation report invalid") from error
    if (finished.tzinfo is None or elapsed >= before[ROOT_VERIFICATION_FIELD]["remaining_seconds"]
            or _bytes(report) != _bytes(expected) or _bytes(current["run"]) != _bytes(_closed(report))):
        raise ValueError("root settlement reconciliation accounting or closed Run differs")
    source = {"order": current["order"], "run": before}
    reader = _FrozenCompletionReader(repository, [current], [source], token)
    actual = _inspect_source(reader, jobs_root, run_id, token)
    if _bytes(actual) != _bytes(observed):
        raise ValueError("root settlement reconciliation evidence changed")
    reader.get_run_with_order(run_id)
    token.raise_if_requested("root_settlement_reconciliation_reload_return")
    return dict(run=copy.deepcopy(current["run"]), reconciliation=copy.deepcopy(report))


def reconcile_stopped_root_settlement(repository, jobs_root, run_id, *, cancellation_token=None):
    """Close bookkeeping, never restart training or repair model artifacts.

    The previous stop upper bound is counted once, not added to an uncommitted
    settlement bill. This attempt's sample excludes its SQL commit tail. A
    failed reconciliation stays consumed, with no fabricated terminal/cost.
    """
    token, before = _start(repository, run_id, cancellation_token)
    saved = before["run"].get(ROOT_FINALIZATION_SETTLEMENT_FIELD)
    if isinstance(saved, dict) and saved.get("phase") == "reconciled":
        return load_reconciled_root_settlement(repository, jobs_root, run_id, cancellation_token=token)
    if not _eligible(before["run"]):
        raise ValueError("root settlement reconciliation requires unconsumed pending claim")
    _limit_deadline(token, before["run"], bill_field=ROOT_VERIFICATION_FIELD)
    reader = _FrozenCompletionReader(repository, [before], [before], token)
    observed = _inspect_source(reader, jobs_root, run_id, token)
    root = Path(jobs_root).absolute() / run_id
    paths = _evidence_paths(root) + _paths(root)
    raws = [_read(path) for path in paths]
    final_files = _final_files(root)
    claim = _claim(run_id, before["run"], _digest(observed))
    claimed = {**before, "run": {**before["run"], ROOT_FINALIZATION_SETTLEMENT_FIELD: claim}}

    def fence():
        if (_evidence_paths(root) + _paths(root) != paths or [_read(path) for path in paths] != raws
                or _final_files(root) != final_files):
            raise ValueError("root settlement reconciliation files changed")

    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, [before])
        fence()
        repository._upsert_run(connection, claimed["run"])
        token.raise_if_requested("root_settlement_reconciliation_claim_commit")
    reader = _FrozenCompletionReader(repository, [claimed], [before], token)
    actual = _inspect_source(reader, jobs_root, run_id, token)
    if _bytes(actual) != _bytes(observed):
        raise ValueError("root settlement reconciliation evidence differs after claim")
    fence()
    token.raise_if_requested("root_settlement_reconciliation_checked")
    report = _report(run_id, before["run"], observed, token.elapsed(),
                     datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"))
    final = _closed(report)
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, [claimed])
        fence()
        repository._upsert_run(connection, final)
        token.raise_if_requested("root_settlement_reconciliation_before_commit")
    return dict(run=copy.deepcopy(final), reconciliation=copy.deepcopy(report))
