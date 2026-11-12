"""Single-use abnormal root finalization close; no recovery or file repairs."""

import copy
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dsnnml.service.tpe_attempt_evidence import _read, _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_seed_completion import _FrozenCompletionReader, _limit_deadline
from dsnnml.service.tpe_seed_root_completion_verification import ROOT_VERIFICATION_FIELD
from dsnnml.service.tpe_seed_root_finalization import ROOT_COMPLETION_FIELD
from dsnnml.service.tpe_seed_root_finalization_inspection import (
    _final_files,
    inspect_root_finalization,
)
from dsnnml.service.tpe_seed_root_finalization_supervision import _evidence_paths

ROOT_FINALIZATION_SETTLEMENT_FIELD = "tpe_seed_root_finalization_settlement"
_PHASES = {"preclaim_stopped", "finalization_interrupted", "failed", "canceled"}


def _report(run_id, before, observed, elapsed, finished, owner_fields=None):
    return dict(version="seeded-tpe-root-finalization-settlement-v1", phase="settled", run_id=run_id,
        before_run=copy.deepcopy(before), observation=copy.deepcopy(observed), finished_at=finished,
        status="canceled" if observed["phase"] == "canceled" else "failed",
        settlement_elapsed_seconds=elapsed, charged_seconds=observed["charged_seconds"] + elapsed,
        remaining_seconds=max(0., observed["remaining_seconds"] - elapsed), reserved_epochs=observed["reserved_epochs"],
        time_scope="through_precommit_settlement_check", settlement_performed=True,
        recovery_authorized=False, run_success_authorized=False, **(owner_fields or {}))


def _owner_fields(root, source, owned, *, admission=False):
    from dsnnml.service.tpe_seed_root_settlement_supervision import _owner_fields as validate

    return validate(root, source, owned, admission=admission)


def _saved_owner_fields(root, source, record):
    fields = _owner_fields(root, source, "supervision_sha256" in record)
    if fields and record["supervision_sha256"] != fields["supervision_sha256"]:
        raise ValueError("root settlement supervision digest differs")
    return fields


def _closed(report):
    return {**copy.deepcopy(report["before_run"]), "status": report["status"],
            "finished_at": report["finished_at"], "error": "Seeded root finalization " + report["observation"]["phase"],
            ROOT_FINALIZATION_SETTLEMENT_FIELD: copy.deepcopy(report)}


def _start(repository, run_id, cancellation_token):
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("root_finalization_settlement_start")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("root finalization settlement requires safe Run id")
    current = copy.deepcopy(repository.get_run_with_order(run_id))
    if not isinstance(current, dict):
        raise ValueError("root finalization settlement Run missing")
    return token, current


def inspect_pending_root_finalization_settlement(repository, jobs_root, run_id, *, cancellation_token=None):
    """Reprove a consumed claim without inferring that its owner has stopped.

    A startup binding alone is not a stop/lease or elapsed-time proof. Neither
    its presence nor a historical proof permits reclamation or billing.
    """
    token, current = _start(repository, run_id, cancellation_token)
    claim = current["run"].get(ROOT_FINALIZATION_SETTLEMENT_FIELD)
    before = claim.get("before_run") if isinstance(claim, dict) else None
    if (not isinstance(before, dict) or before.get("status") != "running"
            or ROOT_COMPLETION_FIELD in before or ROOT_FINALIZATION_SETTLEMENT_FIELD in before):
        raise ValueError("pending root finalization settlement source invalid")
    root = Path(jobs_root).absolute() / run_id
    source = {"order": current["order"], "run": before}
    _limit_deadline(token, before, bill_field=ROOT_VERIFICATION_FIELD)
    owner_fields = _saved_owner_fields(root, source, claim)
    expected = dict(version="seeded-tpe-root-finalization-settlement-v1", phase="settling", run_id=run_id,
                    before_run=before, recovery_authorized=False, run_success_authorized=False, **owner_fields)
    if (_bytes(claim) != _bytes(expected)
            or _bytes(current["run"]) != _bytes({**before, ROOT_FINALIZATION_SETTLEMENT_FIELD: expected})):
        raise ValueError("pending root finalization settlement claim differs")
    reader = _FrozenCompletionReader(repository, [current], [{"order": current["order"], "run": before}], token)
    observed = inspect_root_finalization(reader, jobs_root, run_id, cancellation_token=token)
    if observed["phase"] not in _PHASES or observed["completion_committed"]:
        raise ValueError("pending root finalization requires actual stopped abnormal state")
    reader.get_run_with_order(run_id)
    if _saved_owner_fields(root, source, claim) != owner_fields:
        raise ValueError("pending root settlement ownership changed")
    token.raise_if_requested("pending_root_finalization_settlement_return")
    return dict(version="seeded-tpe-root-finalization-pending-inspection-v1", run_id=run_id,
                phase="settling", observation=copy.deepcopy(observed), owner_liveness="unproven",
                settlement_elapsed_seconds=None, settlement_performed=False,
                recovery_authorized=False, run_success_authorized=False)


def load_settled_root_finalization(repository, jobs_root, run_id, *, cancellation_token=None):
    """Reconstruct the exact closed Run and independently reprove old evidence."""
    token, current = _start(repository, run_id, cancellation_token)
    report = current["run"].get(ROOT_FINALIZATION_SETTLEMENT_FIELD)
    if not isinstance(report, dict) or report.get("phase") != "settled":
        raise ValueError("root finalization lacks committed settlement")
    before, observed = report.get("before_run"), report.get("observation")
    elapsed = report.get("settlement_elapsed_seconds")
    if (not isinstance(before, dict) or before.get("status") != "running"
            or ROOT_COMPLETION_FIELD in before or ROOT_FINALIZATION_SETTLEMENT_FIELD in before
            or not isinstance(observed, dict) or observed.get("phase") not in _PHASES
            or observed.get("completion_committed") is not False or not _seconds(elapsed)):
        raise ValueError("root finalization settlement source invalid")
    _limit_deadline(token, before, bill_field=ROOT_VERIFICATION_FIELD)
    root = Path(jobs_root).absolute() / run_id
    source = {"order": current["order"], "run": before}
    owner_fields = _saved_owner_fields(root, source, report)
    if elapsed >= before[ROOT_VERIFICATION_FIELD]["remaining_seconds"]:
        raise ValueError("root finalization settlement elapsed exceeds observation ceiling")
    try:
        finished = datetime.fromisoformat(report["finished_at"])
    except (KeyError, TypeError, ValueError) as error:
        raise ValueError("root finalization settlement timestamp invalid") from error
    if (finished.tzinfo is None
            or _bytes(report) != _bytes(_report(run_id, before, observed, elapsed, report["finished_at"], owner_fields))
            or _bytes(current["run"]) != _bytes(_closed(report))):
        raise ValueError("root finalization settlement accounting or closed Run differs")
    reader = _FrozenCompletionReader(repository, [current], [source], token)
    actual = inspect_root_finalization(reader, jobs_root, run_id, cancellation_token=token)
    if _bytes(actual) != _bytes(observed):
        raise ValueError("root finalization settled evidence changed")
    reader.get_run_with_order(run_id)
    if _saved_owner_fields(root, source, report) != owner_fields:
        raise ValueError("root settlement ownership changed during reload")
    token.raise_if_requested("root_finalization_settlement_reload_return")
    return dict(run=copy.deepcopy(current["run"]), settlement=copy.deepcopy(report))


def settle_root_finalization(repository, jobs_root, run_id, *, cancellation_token=None, read_only=False,
                             _expected_before=None):
    """Claim once, reprove actual stopped failure, then atomically close its Run.

    Interruption leaves a consumed settling claim, never a fabricated bill.
    The sample includes this admission/inspection, not its SQL commit tail.
    Historical reads do not change cost or grant execution credit.
    """
    token, before = _start(repository, run_id, cancellation_token)
    if _expected_before is not None and (before != _expected_before
            or ROOT_FINALIZATION_SETTLEMENT_FIELD in before["run"]):
        raise ValueError("owned root finalization settlement source changed or consumed")
    if type(read_only) is not bool:
        raise ValueError("root finalization read_only must be boolean")
    saved = before["run"].get(ROOT_FINALIZATION_SETTLEMENT_FIELD)
    if ROOT_FINALIZATION_SETTLEMENT_FIELD in before["run"]:
        if not isinstance(saved, dict) or saved.get("phase") != "settled":
            raise ValueError("root finalization settlement opportunity already consumed")
        return load_settled_root_finalization(repository, jobs_root, run_id, cancellation_token=token)["settlement"]
    if read_only:
        raise ValueError("read-only finalization requires committed settlement")
    if before["run"].get("status") != "running" or ROOT_COMPLETION_FIELD in before["run"]:
        raise ValueError("abnormal finalization settlement cannot close a completed Run")
    _limit_deadline(token, before["run"], bill_field=ROOT_VERIFICATION_FIELD)
    root = Path(jobs_root).absolute() / run_id
    paths = _evidence_paths(root)
    raws = [_read(path) for path in paths]
    claim = dict(version="seeded-tpe-root-finalization-settlement-v1", phase="settling", run_id=run_id,
                 before_run=copy.deepcopy(before["run"]), recovery_authorized=False, run_success_authorized=False)
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, [before])
        owner_fields = _owner_fields(root, before, _expected_before is not None, admission=True)
        claim.update(owner_fields)
        claimed = {**before, "run": {**before["run"], ROOT_FINALIZATION_SETTLEMENT_FIELD: claim}}
        repository._upsert_run(connection, claimed["run"])
        token.raise_if_requested("root_finalization_settlement_claim_commit")
    reader = _FrozenCompletionReader(repository, [claimed], [before], token)
    observed = inspect_root_finalization(reader, jobs_root, run_id, cancellation_token=token)
    if observed["phase"] not in _PHASES or observed["completion_committed"]:
        raise ValueError("root finalization settlement requires actual stopped abnormal state")

    def fence():
        if _owner_fields(root, before, _expected_before is not None, admission=True) != owner_fields:
            raise ValueError("root settlement ownership changed before commit")
        if (_evidence_paths(root) != paths or [_read(path) for path in paths] != raws
                or _final_files(root) != (observed["files_may_exist"], observed["files"])):
            raise ValueError("root finalization settlement files changed")
    fence()
    token.raise_if_requested("root_finalization_settlement_checked")
    report = _report(run_id, before["run"], observed, token.elapsed(),
                     datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"), owner_fields)
    final = _closed(report)
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, [claimed])
        fence()
        repository._upsert_run(connection, final)
        token.raise_if_requested("root_finalization_settlement_before_commit")
    return copy.deepcopy(report)
