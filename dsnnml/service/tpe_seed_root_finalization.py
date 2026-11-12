"""Single-use root finalization and independent historical completion proof."""

import copy
import os
import re
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.tpe_attempt_evidence import _read, _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline, _publish
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_seed_completion import _digest, _FrozenCompletionReader, _limit_deadline
from dsnnml.service.tpe_seed_root_completion_verification import (
    ROOT_VERIFICATION_FIELD,
    inspect_root_completion_verification,
)

ROOT_COMPLETION_FIELD = "tpe_seed_root_completion"
ROOT_FINALIZATION_FIELD = "tpe_seed_root_finalization"


def _final_run(entry):
    evidence = entry["evidence"]
    return {**copy.deepcopy(entry["before_run"]), "status": "succeeded", "finished_at": entry["finished_at"],
        "error": None, "summary": copy.deepcopy(evidence["summary"]), "acceptance": copy.deepcopy(evidence["acceptance"]),
        "acceptance_status": evidence["acceptance"]["status"], ROOT_COMPLETION_FIELD: copy.deepcopy(entry),
        ROOT_FINALIZATION_FIELD: copy.deepcopy(entry["finalization"])}


def _finalization_report(run_id, bill, phase, elapsed):
    return dict(version="seeded-tpe-root-finalization-v1", phase=phase, run_id=run_id, source_bill_sha256=_digest(bill),
        elapsed_seconds=elapsed, charged_seconds=bill["charged_seconds"] + elapsed,
        remaining_seconds=max(0., bill["remaining_seconds"] - elapsed), reserved_epochs=bill["reserved_epochs"],
        time_scope="through_final_evidence_check", run_success_authorized=False)


def finalize_verified_root_run(repository, jobs_root, run_id, *, cancellation_token=None):
    """Consume once, revalidate, write immutable files and commit with CAS.

    Cost sampling precedes terminal receipt persistence. That small bookkeeping
    tail is deadline-checked but not claimed as measured execution time.
    """
    token = _Deadline(3600, cancellation_token)
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("root finalization requires safe Run id")
    token.raise_if_requested("seeded_root_finalization_start")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    if ROOT_COMPLETION_FIELD in run:
        return load_completed_root_run(repository, jobs_root, run_id, cancellation_token=token)["run"], True
    if ROOT_FINALIZATION_FIELD in run:
        raise ValueError("seeded finalization opportunity already consumed")
    bill = run.get(ROOT_VERIFICATION_FIELD)
    if (not isinstance(bill, dict) or bill.get("phase") != "verified" or bill.get("settlement_performed") is not True
            or bill.get("run_success_authorized") is not False or run.get("status") != "running"):
        raise ValueError("owned finalization requires committed verified proof")
    _limit_deadline(token, run, bill_field=ROOT_VERIFICATION_FIELD)
    root = Path(jobs_root).absolute() / run_id
    directory = root / "seeded-tpe-root-completion"
    authorities = [before]
    if authorities[-1] != before or os.path.lexists(directory) or directory.resolve() != directory:
        raise ValueError("seeded finalization authority changed or unconfirmed files exist")
    claim = dict(version="seeded-tpe-root-finalization-v1", phase="finalizing", run_id=run_id,
                 source_bill_sha256=_digest(bill), run_success_authorized=False)
    claimed = [{**before, "run": {**run, ROOT_FINALIZATION_FIELD: claim}}]
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        repository._upsert_run(connection, claimed[-1]["run"])
        token.raise_if_requested("seeded_root_finalization_claim_commit")
    reader = _FrozenCompletionReader(repository, claimed, authorities, token)
    try:
        result = inspect_root_completion_verification(reader, root.parent, run_id, cancellation_token=token)
        evidence = result["evidence"]
        if result["settlement"] != bill:
            raise ValueError("seeded finalization source bill changed")
        token.raise_if_requested("seeded_root_finalization_directory")
        directory.mkdir()
        _publish(directory / "card.json", evidence["final_card"])
        if inspect_root_completion_verification(reader, root.parent, run_id, cancellation_token=token) != result:
            raise ValueError("seeded finalization evidence changed")
        if _read(directory / "card.json") != _bytes(evidence["final_card"]):
            raise ValueError("seeded final card changed")
        token.raise_if_requested("seeded_root_finalization_evidence_checked")
        cost = _finalization_report(run_id, bill, "completed", token.elapsed())
        entry = dict(version="seeded-tpe-root-completion-v1", run_id=run_id, before_run=run, evidence=evidence,
            finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
            final_card_sha256=_digest(evidence["final_card"]), finalization=cost)
        final = _final_run(entry)
        values = {"card.json": evidence["final_card"], "entry.json": entry, "run.json": final}
        for name in ("entry.json", "run.json"):
            token.raise_if_requested("seeded_root_finalization_receipt")
            _publish(directory / name, values[name])
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, claimed)
            if any(_read(directory / name) != _bytes(value) for name, value in values.items()):
                raise ValueError("seeded finalization files changed before commit")
            repository._upsert_run(connection, final)
            token.raise_if_requested("seeded_root_finalization_before_commit")
        return copy.deepcopy(final), False
    except Exception as error:
        try:
            report = _finalization_report(run_id, bill, "canceled" if isinstance(error, CancellationRequested) else "failed", token.elapsed())
            report.update(error_type=type(error).__name__, files_may_exist=os.path.lexists(directory))
            with repository._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                repository._assert_authority(connection, claimed)
                repository._upsert_run(connection, {**run, ROOT_FINALIZATION_FIELD: report})
            error.seeded_root_finalization = report
        except Exception as settlement_error:
            error.seeded_root_finalization_error = str(settlement_error)[:1000]
        raise


def load_completed_root_run(repository, jobs_root, run_id, *, cancellation_token=None):
    """Reprove final files, accounting, actual owned verification and numerics."""
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("root_completed_reload_start")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("root completed reload requires safe Run id")
    current = copy.deepcopy(repository.get_run_with_order(run_id))
    run = current.get("run", {}) if isinstance(current, dict) else {}
    entry = run.get(ROOT_COMPLETION_FIELD)
    if (run.get("job_id") != run_id or run.get("status") != "succeeded" or not isinstance(entry, dict)
            or set(entry) != {"version", "run_id", "before_run", "evidence", "finished_at", "final_card_sha256", "finalization"}
            or entry["version"] != "seeded-tpe-root-completion-v1" or entry["run_id"] != run_id
            or not isinstance(entry["before_run"], dict) or not isinstance(entry["evidence"], dict)):
        raise ValueError("root completed Run lacks committed binding")
    previous = entry["before_run"]
    evidence = entry["evidence"]
    bill = previous.get(ROOT_VERIFICATION_FIELD)
    cost = entry["finalization"]
    if (previous.get("job_id") != run_id or previous.get("status") != "running"
            or ROOT_COMPLETION_FIELD in previous or ROOT_FINALIZATION_FIELD in previous
            or not isinstance(bill, dict) or bill.get("phase") != "verified"
            or not isinstance(cost, dict) or not _seconds(cost.get("elapsed_seconds"))
            or not _seconds(bill.get("remaining_seconds")) or cost["elapsed_seconds"] >= bill["remaining_seconds"]
            or _digest(cost) != _digest(_finalization_report(run_id, bill, "completed", cost["elapsed_seconds"]))
            or evidence.get("version") != "seeded-tpe-root-completion-evidence-v1" or evidence.get("run_id") != run_id
            or evidence.get("run_success_authorized") is not False
            or not all(isinstance(evidence.get(k), dict) for k in ("summary", "acceptance", "final_card"))):
        raise ValueError("root completion evidence or accounting invalid")
    # Historical observation cannot restart execution. Use the verified proof's
    # observation ceiling, not the possibly tiny tail left by final persistence.
    _limit_deadline(token, previous, bill_field=ROOT_VERIFICATION_FIELD)
    try:
        finished = datetime.fromisoformat(entry["finished_at"])
    except (TypeError, ValueError) as error:
        raise ValueError("root completion timestamp invalid") from error
    if finished.tzinfo is None or _bytes(run) != _bytes(_final_run(entry)):
        raise ValueError("root completed state differs from committed lifecycle")
    root = Path(jobs_root).absolute() / run_id
    directory = root / "seeded-tpe-root-completion"
    if root.resolve(strict=True) != root or directory.resolve(strict=True) != directory:
        raise ValueError("root completion files redirected")
    expected = {"entry.json": entry, "run.json": run, "card.json": evidence["final_card"]}

    def verify_files():
        if (any(_read(directory / name) != _bytes(value) for name, value in expected.items())
                or _digest(evidence["final_card"]) != entry["final_card_sha256"]):
            raise ValueError("root completion files differ from committed evidence")

    verify_files()
    frozen = [{"order": current["order"], "run": previous}]
    reader = _FrozenCompletionReader(repository, [current], frozen, token)
    proved = inspect_root_completion_verification(reader, jobs_root, run_id, cancellation_token=token)
    if _digest(proved["evidence"]) != _digest(evidence) or _digest(proved["settlement"]) != _digest(bill):
        raise ValueError("root completed evidence differs from current proof")
    verify_files()
    reader.get_run_with_order(run_id)
    token.raise_if_requested("root_completed_reload_return")
    return dict(run=copy.deepcopy(run), evidence=copy.deepcopy(evidence))
