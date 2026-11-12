"""Root publication accounting from actual owned stop, without Run admission."""

import copy
import hashlib
import os
import re
from pathlib import Path

from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_publication import _targets
from dsnnml.service.tpe_seed_completion import _FrozenCompletionReader
from dsnnml.service.tpe_seed_root_export_settlement import (
    ROOT_EXPORT_SETTLEMENT_FIELD,
    settle_root_export,
)
from dsnnml.service.tpe_seed_root_publication import ROOT_PUBLICATION_FIELD
from dsnnml.service.tpe_seed_root_publication_inspection import (
    _inspect_root_publication,
)
from dsnnml.service.tpe_seed_root_publication_supervision import inspect_root_publication_stopped

ROOT_PUBLICATION_SETTLEMENT_FIELD = "tpe_seed_root_publication_settlement"


def settle_root_publication(repository, jobs_root, run_id, *, cancellation_token=None, read_only=False):
    """Reprove committed success/failure or preclaim stop; never repair files.

    A stopped, exact publishing claim without receipt is interruption evidence.
    Other unknown states are refused, not promoted or silently retried.
    Observation time does not grant a fresh execution budget.
    """
    if type(read_only) is not bool:
        raise ValueError("root publication read_only must be boolean")
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("root_publication_settlement_start")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("root publication settlement requires safe Run id")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    if not isinstance(before, dict):
        raise ValueError("root publication Run missing")
    root = Path(jobs_root).absolute() / run_id
    bill = before["run"].get(ROOT_EXPORT_SETTLEMENT_FIELD)
    if (not isinstance(bill, dict) or not _seconds(bill.get("remaining_seconds"))
            or not 0 < bill["remaining_seconds"] <= 3600):
        raise ValueError("root publication source budget missing")
    token.seconds = bill["remaining_seconds"]
    base = {**before, "run": {k: v for k, v in before["run"].items() if k != ROOT_PUBLICATION_SETTLEMENT_FIELD}}
    source = {**base, "run": {k: v for k, v in base["run"].items() if k != ROOT_PUBLICATION_FIELD}}
    reader = _FrozenCompletionReader(repository, [before], [base], token)
    source_reader = _FrozenCompletionReader(repository, [before], [source], token)

    def verify_source():
        if _bytes(settle_root_export(source_reader, jobs_root, run_id, cancellation_token=token, read_only=True)) != _bytes(bill):
            raise ValueError("root publication original export changed")

    def source_fence():
        # Full numerical export proof brackets the entire observation below.
        # Nested file inspections still fence current authority and hash files,
        # but need not replay that same numerical proof again.
        source_reader.get_run_with_order(run_id)

    verify_source()
    context = prepare_seeded_tpe_order(before["order"], root, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    stopped = inspect_root_publication_stopped(request, before["order"], bill)
    upper = stopped["elapsed_seconds_upper_bound"]
    receipt = root / "seeded-tpe-root-publication.json"
    terminal = base["run"].get(ROOT_PUBLICATION_FIELD)
    raw = None
    elapsed = None
    artifacts = {}
    if ROOT_PUBLICATION_FIELD not in base["run"]:
        phase = "preclaim_stopped"

        def verify_absent():
            if any(os.path.lexists(path) for path in [receipt, *_targets(root).values(), root / "card.json"]):
                raise ValueError("root preclaim stop has publication artifacts")
        verify_absent()
    elif isinstance(terminal, dict) and terminal.get("phase") == "publishing":
        expected_claim = dict(version="seeded-tpe-root-publication-v1", phase="publishing", run_id=run_id,
            source_bill_sha256=hashlib.sha256(_bytes(bill)).hexdigest(), run_success_authorized=False)
        if _bytes(terminal) != _bytes(expected_claim):
            raise ValueError("root interrupted publication claim differs")
        if os.path.lexists(receipt):
            _inspect_root_publication(reader, jobs_root, run_id, cancellation_token=token,
                                      uncommitted=True, _verify_source=source_fence)
            raw = _read(receipt)
            observed = _decode(raw)
            elapsed = observed["publication_elapsed_seconds"]
            if not _seconds(elapsed) or elapsed > upper:
                raise ValueError("root uncommitted publication elapsed exceeds owned stop")
            artifacts = observed["artifacts"]
            phase = "commit_uncertain"
        else:
            phase = "publication_interrupted"
    elif isinstance(terminal, dict) and terminal.get("phase") in {"published", "failed", "canceled"}:
        phase = terminal["phase"]
        elapsed = terminal.get("publication_elapsed_seconds")
        if not _seconds(elapsed) or elapsed > upper:
            raise ValueError("root publication elapsed exceeds actual stop")
        if phase == "published":
            if stopped["exitcode"] != 0 or stopped["timed_out"] or upper >= bill["remaining_seconds"]:
                raise ValueError("root published state lacks successful owned stop within budget")
            _inspect_root_publication(reader, jobs_root, run_id, cancellation_token=token,
                                      _verify_source=source_fence)
            raw = _read(receipt)
            artifacts = terminal["artifacts"]
        else:
            expected = dict(version="seeded-tpe-root-publication-v1", phase=phase, run_id=run_id,
                source_bill_sha256=hashlib.sha256(_bytes(bill)).hexdigest(), run_success_authorized=False,
                publication_elapsed_seconds=elapsed, charged_seconds=bill["charged_seconds"] + elapsed,
                remaining_seconds=max(0., bill["remaining_seconds"] - elapsed), reserved_epochs=bill["reserved_epochs"],
                artifacts_may_exist=terminal.get("artifacts_may_exist"), error_type=terminal.get("error_type"))
            if (type(terminal.get("artifacts_may_exist")) is not bool
                    or not isinstance(terminal.get("error_type"), str) or not 0 < len(terminal["error_type"]) <= 200
                    or _bytes(terminal) != _bytes(expected) or os.path.lexists(receipt)):
                raise ValueError("root failed publication terminal differs or receipt exists")
    else:
        raise ValueError("root publication settlement requires terminal or preclaim stop")
    verify_source()
    if phase in {"published", "commit_uncertain"}:
        _inspect_root_publication(reader, jobs_root, run_id, cancellation_token=token,
                                  uncommitted=phase == "commit_uncertain", _verify_source=source_fence)
        if _read(receipt) != raw:
            raise ValueError("root publication receipt changed during settlement")
    elif phase == "preclaim_stopped":
        verify_absent()
    elif os.path.lexists(receipt):
        raise ValueError("root failed publication receipt appeared")
    if inspect_root_publication_stopped(request, before["order"], bill) != stopped:
        raise ValueError("root publication owned stop changed")
    reader.get_run_with_order(run_id)
    report = dict(version="seeded-tpe-root-publication-settlement-v1", run_id=run_id, phase=phase,
        source_bill_sha256=hashlib.sha256(_bytes(bill)).hexdigest(), stopped=stopped,
        terminal_sha256=(hashlib.sha256(_bytes(_decode(raw) if phase == "commit_uncertain" else terminal)).hexdigest()
                         if terminal is not None and phase != "publication_interrupted" else None),
        receipt_sha256=hashlib.sha256(raw).hexdigest() if raw is not None else None,
        publication_seconds_observed=elapsed, publication_seconds_upper_bound=upper,
        charged_seconds=bill["charged_seconds"] + upper,
        remaining_seconds=max(0., bill["remaining_seconds"] - upper), reserved_epochs=bill["reserved_epochs"],
        artifacts=artifacts, settlement_performed=True, run_success_authorized=False)
    if phase == "publication_interrupted":
        report.update(claim_sha256=hashlib.sha256(_bytes(terminal)).hexdigest(), artifacts_may_exist=True)
    elif phase == "commit_uncertain":
        report.update(claim_sha256=hashlib.sha256(_bytes(terminal)).hexdigest(), terminal_phase="published")
    saved = before["run"].get(ROOT_PUBLICATION_SETTLEMENT_FIELD)
    if saved is not None and _bytes(saved) != _bytes(report):
        raise ValueError("root publication settlement conflicts with protected report")
    token.raise_if_requested("root_publication_settlement_checked")
    if read_only:
        if saved is None:
            raise ValueError("read-only root publication requires committed settlement")
        return report
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, [before])
        if saved is None:
            repository._upsert_run(connection, {**before["run"], ROOT_PUBLICATION_SETTLEMENT_FIELD: report})
        token.raise_if_requested("root_publication_settlement_commit")
    return report
