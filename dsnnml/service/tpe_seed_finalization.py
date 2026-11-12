"""Single-use finalization of a supervised proof; preserve unsuccessful attempts."""

import copy
import os
from datetime import datetime, timedelta, timezone
from pathlib import Path

from dsnnml._paths import io_path, plain_path
from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.tpe_attempt_evidence import _read
from dsnnml.service.tpe_cnn_execution import _Deadline, _publish
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT
from dsnnml.service.tpe_seed_authority import capture_seeded_retry_chain
from dsnnml.service.tpe_seed_completion import (
    COMPLETION_FIELD,
    FINALIZATION_FIELD,
    VERIFICATION_FIELD,
    _digest,
    _final_run,
    _FrozenCompletionReader,
    _limit_deadline,
    load_completed_seeded_run,
)
from dsnnml.service.tpe_seed_completion_verification import inspect_seeded_completion_verification


def _finalization_report(run_id, bill, phase, elapsed):
    return dict(version="seeded-tpe-finalization-v1", phase=phase, run_id=run_id, source_bill_sha256=_digest(bill),
        elapsed_seconds=elapsed, charged_seconds=bill["charged_seconds"] + elapsed,
        remaining_seconds=max(0., bill["remaining_seconds"] - elapsed), reserved_epochs=bill["reserved_epochs"],
        time_scope="through_final_evidence_check", run_success_authorized=False)


def finalize_verified_seeded_run(repository, jobs_root, run_id, *, cancellation_token=None):
    """Consume once, revalidate, write immutable files and commit with CAS.

    Cost sampling precedes terminal receipt persistence. That small bookkeeping
    tail is deadline-checked but not claimed as measured execution time.
    """
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("seeded_finalization_start")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    run = before.get("run", {}) if isinstance(before, dict) else {}
    if COMPLETION_FIELD in run:
        return load_completed_seeded_run(repository, jobs_root, run_id, cancellation_token=token)["run"], True
    if FINALIZATION_FIELD in run:
        raise ValueError("seeded finalization opportunity already consumed")
    bill = run.get(VERIFICATION_FIELD)
    if (not isinstance(bill, dict) or bill.get("phase") != "verified" or bill.get("settlement_performed") is not True
            or bill.get("run_success_authorized") is not False or run.get("status") != "running"):
        raise ValueError("owned finalization requires committed verified proof")
    _limit_deadline(token, run, bill_field=VERIFICATION_FIELD)
    root = Path(jobs_root).absolute() / run_id
    directory = root / "seeded-tpe-completion"
    authorities = capture_seeded_retry_chain(repository, root.parent, run["source_job_id"], run_id,
        cancellation_token=token, _contract=SEEDED_CONTRACT)
    if (authorities[-1] != before or os.path.lexists(io_path(directory))
            or plain_path(io_path(directory).resolve()) != directory):
        raise ValueError("seeded finalization authority changed or unconfirmed files exist")
    claim = dict(version="seeded-tpe-finalization-v1", phase="finalizing", run_id=run_id,
                 source_bill_sha256=_digest(bill), run_success_authorized=False)
    claimed = [*authorities[:-1], {**before, "run": {**run, FINALIZATION_FIELD: claim}}]
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        repository._upsert_run(connection, claimed[-1]["run"])
        token.raise_if_requested("seeded_finalization_claim_commit")
    reader = _FrozenCompletionReader(repository, claimed, authorities, token)
    try:
        result = inspect_seeded_completion_verification(reader, root.parent, run_id, cancellation_token=token)
        evidence = result["evidence"]
        if result["settlement"] != bill:
            raise ValueError("seeded finalization source bill changed")
        token.raise_if_requested("seeded_finalization_directory")
        io_path(directory).mkdir()
        _publish(directory / "card.json", evidence["final_card"])
        if inspect_seeded_completion_verification(reader, root.parent, run_id, cancellation_token=token) != result:
            raise ValueError("seeded finalization evidence changed")
        if _read(directory / "card.json") != _bytes(evidence["final_card"]):
            raise ValueError("seeded final card changed")
        token.raise_if_requested("seeded_finalization_evidence_checked")
        cost = _finalization_report(run_id, bill, "completed", token.elapsed())
        entry = dict(version="seeded-tpe-completion-v2", run_id=run_id, before_run=run, evidence=evidence,
            finished_at=datetime.now(timezone(timedelta(hours=8))).isoformat(timespec="seconds"),
            final_card_sha256=_digest(evidence["final_card"]), finalization=cost)
        final = _final_run(entry)
        values = {"card.json": evidence["final_card"], "entry.json": entry, "run.json": final}
        for name in ("entry.json", "run.json"):
            token.raise_if_requested("seeded_finalization_receipt")
            _publish(directory / name, values[name])
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, claimed)
            if any(_read(directory / name) != _bytes(value) for name, value in values.items()):
                raise ValueError("seeded finalization files changed before commit")
            repository._upsert_run(connection, final)
            token.raise_if_requested("seeded_finalization_before_commit")
        return copy.deepcopy(final), False
    except Exception as error:
        try:
            report = _finalization_report(run_id, bill, "canceled" if isinstance(error, CancellationRequested) else "failed", token.elapsed())
            report.update(error_type=type(error).__name__, files_may_exist=os.path.lexists(io_path(directory)))
            with repository._connect() as connection:
                connection.execute("BEGIN IMMEDIATE")
                repository._assert_authority(connection, claimed)
                repository._upsert_run(connection, {**run, FINALIZATION_FIELD: report})
            error.seeded_finalization = report
        except Exception as settlement_error:
            error.seeded_finalization_error = str(settlement_error)[:1000]
        raise
