"""Root committed export reconciliation using real stop and numerical source."""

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
from dsnnml.service.tpe_seed_completion import _FrozenCompletionReader
from dsnnml.service.tpe_seed_export_settlement import _inspect_export_artifacts
from dsnnml.service.tpe_seed_root_delivery import ROOT_DELIVERY_FIELD, load_seeded_root_reservation
from dsnnml.service.tpe_seed_root_export_supervision import inspect_root_export_stopped

ROOT_EXPORT_SETTLEMENT_FIELD = "tpe_seed_root_export_settlement"


def settle_root_export(repository, jobs_root, run_id, *, cancellation_token=None, read_only=False, mode="committed"):
    """Persist or independently reload a committed terminal; no publication.

    Interrupted and uncommitted modes never grant successful publication.
    Reinspection uses a bounded observation clock, not new execution credit.
    """
    if type(read_only) is not bool or mode not in {"committed", "interrupted", "uncommitted"}:
        raise ValueError("invalid root settlement mode")
    token = _Deadline(3600, cancellation_token)
    token.raise_if_requested("root_export_settlement_start")
    if not isinstance(run_id, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id):
        raise ValueError("root export settlement requires safe Run id")
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    if not isinstance(before, dict):
        raise ValueError("root export Run is missing")
    root = Path(jobs_root).absolute() / run_id
    reserved_raw = _read(root / "seeded-tpe-export-reserved.json")
    reserved = _decode(reserved_raw)
    frozen = {**before, "run": {**{k: v for k, v in before["run"].items() if k != ROOT_EXPORT_SETTLEMENT_FIELD},
                               ROOT_DELIVERY_FIELD: reserved}}
    reader = _FrozenCompletionReader(repository, [before], [frozen], token)
    if load_seeded_root_reservation(reader, jobs_root, run_id, cancellation_token=token) != reserved:
        raise ValueError("root export reservation differs")
    token.seconds = min(token.seconds, reserved["remaining_seconds"])
    token.raise_if_requested("root_export_settlement_budget")
    compiled = prepare_seeded_tpe_order(before["order"], root, run_id)
    compiled["context"].cancellation_token = token
    context = compiled["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    stopped = inspect_root_export_stopped(request, before["order"], reserved)
    terminal_path = root / "seeded-tpe-delivery/terminal.json"
    if mode == "interrupted":
        target = terminal_path.parent

        def observe():
            if os.path.lexists(terminal_path):
                raise ValueError("interrupted root export requires absent terminal")
            current = repository.get_run_with_order(run_id)
            if current != before:
                raise ValueError("interrupted root export authority changed")
            state = current["run"].get(ROOT_DELIVERY_FIELD)
            if state not in (reserved, {**reserved, "phase": "executing"}):
                raise ValueError("interrupted root export lacks exact uncommitted claim")
            present = os.path.lexists(target)
            raw_reservation = None
            if state == reserved:
                if present:
                    raise ValueError("unclaimed root export has unexpected target")
                phase = "preclaim_stopped"
            elif present:
                if target.resolve(strict=True) != target or not target.is_dir():
                    raise ValueError("interrupted root export target redirected")
                raw_reservation = _read(target / "reservation.json")
                if _decode(raw_reservation) != reserved:
                    raise ValueError("interrupted root export reservation changed")
                phase = "export_interrupted"
            else:
                phase = "claimed_unstarted"
            return phase, raw_reservation

        observed = observe()
        if (load_seeded_root_reservation(reader, jobs_root, run_id, cancellation_token=token) != reserved
                or inspect_root_export_stopped(request, before["order"], reserved) != stopped or observe() != observed):
            raise ValueError("interrupted root export evidence changed")
        upper = stopped["elapsed_seconds_upper_bound"]
        report = dict(version="seeded-tpe-root-export-settlement-v1", run_id=run_id, phase=observed[0], terminal_phase=None,
            reservation_sha256=hashlib.sha256(reserved_raw).hexdigest(), terminal_sha256=None,
            stopped=stopped, artifacts={}, execution_seconds_observed=None, execution_seconds_upper_bound=upper,
            charged_seconds=reserved["charged_seconds"] + upper,
            remaining_seconds=max(0., reserved["remaining_seconds"] - upper), reserved_epochs=reserved["reserved_epochs"],
            settlement_performed=True, publication_authorized=False)
        return _save_report(repository, before, report, token, read_only)
    raw = _read(terminal_path)
    terminal = _decode(raw)
    expected_keys = {"version", "run_id", "phase", "reservation_sha256", "execution_elapsed_seconds",
                     "charged_seconds", "remaining_seconds", "reserved_epochs", "artifacts", "error_type", "publication_authorized"}
    if (not isinstance(terminal, dict) or set(terminal) != expected_keys
            or terminal["version"] != "seeded-tpe-root-export-v1" or terminal["run_id"] != run_id
            or terminal["phase"] not in {"exported", "failed", "canceled"}
            or terminal["publication_authorized"] is not False
            or terminal["reservation_sha256"] != hashlib.sha256(reserved_raw).hexdigest()
            or _bytes(before["run"].get(ROOT_DELIVERY_FIELD)) != _bytes(
                {**reserved, "phase": "executing"} if mode == "uncommitted" else {**reserved, **terminal})
            or _decode(_read(root / "seeded-tpe-delivery/reservation.json")) != reserved):
        raise ValueError("root export lacks matching committed terminal")
    elapsed, upper = terminal["execution_elapsed_seconds"], stopped["elapsed_seconds_upper_bound"]
    if (not all(_seconds(terminal[k]) for k in ("execution_elapsed_seconds", "charged_seconds", "remaining_seconds"))
            or upper < elapsed or terminal["charged_seconds"] != reserved["charged_seconds"] + elapsed
            or terminal["remaining_seconds"] != max(0., reserved["remaining_seconds"] - elapsed)
            or type(terminal["reserved_epochs"]) is not int or terminal["reserved_epochs"] != reserved["reserved_epochs"]):
        raise ValueError("root export cumulative time or epoch accounting differs")
    if terminal["phase"] == "exported":
        if (terminal["error_type"] is not None or elapsed >= reserved["remaining_seconds"]
                or (mode != "uncommitted" and (stopped["exitcode"] != 0 or stopped["timed_out"] or upper >= reserved["remaining_seconds"]))):
            raise ValueError("root exported terminal conflicts with owned stop")
    elif not isinstance(terminal["error_type"], str) or not 1 <= len(terminal["error_type"]) <= 128:
        raise ValueError("root export failure lacks bounded error")
    selection = reserved["source"]["selection"]
    artifacts = _inspect_export_artifacts(root, compiled, selection, terminal)
    if (load_seeded_root_reservation(reader, jobs_root, run_id, cancellation_token=token) != reserved
            or _read(terminal_path) != raw or _read(root / "seeded-tpe-export-reserved.json") != reserved_raw
            or inspect_root_export_stopped(request, before["order"], reserved) != stopped
            or _inspect_export_artifacts(root, compiled, selection, terminal) != artifacts):
        raise ValueError("root export evidence changed during settlement")
    report = dict(version="seeded-tpe-root-export-settlement-v1", run_id=run_id,
        phase="commit_uncertain" if mode == "uncommitted" else terminal["phase"], terminal_phase=terminal["phase"],
        reservation_sha256=terminal["reservation_sha256"], terminal_sha256=hashlib.sha256(raw).hexdigest(),
        stopped=stopped, artifacts=artifacts, execution_seconds_observed=elapsed, execution_seconds_upper_bound=upper,
        charged_seconds=reserved["charged_seconds"] + upper,
        remaining_seconds=max(0., reserved["remaining_seconds"] - upper), reserved_epochs=reserved["reserved_epochs"],
        settlement_performed=True, publication_authorized=False)
    return _save_report(repository, before, report, token, read_only)


def _save_report(repository, before, report, token, read_only):
    saved = before["run"].get(ROOT_EXPORT_SETTLEMENT_FIELD)
    if saved is not None and _bytes(saved) != _bytes(report):
        raise ValueError("root export settlement conflicts with protected report")
    token.raise_if_requested("root_export_settlement_checked")
    if read_only:
        if saved is None:
            raise ValueError("read-only root export requires committed settlement")
        return report
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, [before])
        if saved is None:
            repository._upsert_run(connection, {**before["run"], ROOT_EXPORT_SETTLEMENT_FIELD: report})
        token.raise_if_requested("root_export_settlement_commit")
    return report
