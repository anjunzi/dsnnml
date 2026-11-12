"""Committed export, real stopped owner and immutable artifacts reconciled."""

import hashlib
import math
import os

from dsnnml._paths import io_path, plain_path
from dsnnml.service.cnn_execution import _sha256
from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_seed_audit import reuse_seeded_export_read
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT, prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_authority import capture_seeded_retry_chain
from dsnnml.service.tpe_seed_delivery_source import inspect_delivery_source
from dsnnml.service.tpe_seed_export_supervision import export_binding, inspect_seeded_export_stopped
from dsnnml.service.tpe_seed_selection import inspect_seeded_selection
from dsnnml.service.tpe_seed_settlement import (
    DELIVERY_FIELD,
    EXPORT_SETTLEMENT_FIELD,
)


@reuse_seeded_export_read
def settle_seeded_export(repository, request, order, reserved, *, cancellation_token=None, uncommitted=False,
                         _publication_claim=None, _read_only=False, _closed_status=None):
    """Persist one fully checked report; does not approve publication or recovery.

    A missing/uncommitted terminal is not treated as success or zero elapsed.
    Source revalidation is required even on idempotent reads of this report.
    """
    if type(uncommitted) is not bool or type(_read_only) is not bool:
        raise ValueError("uncommitted mode must be boolean")
    if _closed_status is not None and (not _read_only or _closed_status != "failed" or uncommitted):
        raise ValueError("closed export inspection requires a committed read-only failed Run")
    root, binding = export_binding(request, order, reserved)
    source_id = repository.get_run_with_order(root.name)["run"]["source_job_id"]
    def authorities():
        return capture_seeded_retry_chain(repository, root.parent, source_id, root.name,
                                       cancellation_token=cancellation_token, _contract=SEEDED_CONTRACT,
                                       _closed_status=_closed_status)
    before = authorities()
    current = before[-1]["run"].get(DELIVERY_FIELD)
    terminal_path = root / "seeded-tpe-delivery/terminal.json"
    raw = _read(terminal_path)
    terminal = _decode(raw)
    keys = {"version", "run_id", "phase", "reservation_sha256", "execution_elapsed_seconds", "charged_seconds",
            "remaining_seconds", "reserved_epochs", "artifacts", "error_type", "publication_authorized"}
    if (before[-1]["order"] != order or not isinstance(terminal, dict) or set(terminal) != keys
            or terminal["version"] != "seeded-tpe-export-terminal-v1" or terminal["run_id"] != root.name
            or terminal["phase"] not in {"exported", "failed", "canceled"}
            or terminal["publication_authorized"] is not False
            or terminal["reservation_sha256"] != binding["reservation_sha256"]
            or current != ({**reserved, "phase": "executing"} if uncommitted else {**reserved, **terminal})
            or _decode(_read(root / "seeded-tpe-delivery/reservation.json")) != reserved):
        raise ValueError("seeded export terminal differs from committed reservation")
    stopped = inspect_seeded_export_stopped(request, order, reserved)
    for item, names in ((reserved, ("charged_seconds", "remaining_seconds", "verification_elapsed_seconds")),
                        (terminal, ("execution_elapsed_seconds", "charged_seconds", "remaining_seconds"))):
        if not all(_seconds(item.get(name)) for name in names):
            raise ValueError("invalid seeded export time")
    elapsed, upper = terminal["execution_elapsed_seconds"], stopped["elapsed_seconds_upper_bound"]
    source = reserved["source"]
    if (terminal["charged_seconds"] != reserved["charged_seconds"] + elapsed
            or terminal["remaining_seconds"] != max(0., reserved["remaining_seconds"] - elapsed)
            or type(terminal["reserved_epochs"]) is not int or terminal["reserved_epochs"] != reserved["reserved_epochs"]
            or reserved["reserved_epochs"] != source["reserved_epochs"] or upper < elapsed
            or not math.isclose(reserved["charged_seconds"], source["charged_seconds"] + reserved["verification_elapsed_seconds"], abs_tol=1e-9)
            or not math.isclose(reserved["remaining_seconds"], source["remaining_seconds"] - reserved["verification_elapsed_seconds"], abs_tol=1e-9)):
        raise ValueError("seeded export cumulative accounting differs")
    phase = terminal["phase"]
    if phase == "exported":
        if (terminal["error_type"] is not None or elapsed >= reserved["remaining_seconds"]
                or (not uncommitted and (stopped["timed_out"] or stopped["exitcode"] != 0
                                         or upper >= reserved["remaining_seconds"]))):
            raise ValueError("seeded export success conflicts with stopped owner")
    elif not isinstance(terminal["error_type"], str) or not 1 <= len(terminal["error_type"]) <= 128:
        raise ValueError("seeded export failure lacks bounded error")
    def source_report():
        return inspect_delivery_source(repository, request, order, cancellation_token=cancellation_token,
                                    _delivery_claim=current, _publication_claim=_publication_claim, _read_only=_read_only,
                                    _closed_status=_closed_status)
    if source_report() != source:
        raise ValueError("seeded export training source changed")
    compiled = prepare_seeded_tpe_order(order, root, root.name)
    compiled["context"].cancellation_token = cancellation_token
    selected = inspect_seeded_selection(compiled, expected_journal_sha256=source["journal_sha256"],
                                        timeout_seconds=compiled["timeout_seconds"], cancellation_token=cancellation_token)
    def stable(value):
        return {k: v for k, v in value.items() if k != "verification_elapsed_seconds"}
    if stable(selected) != stable(reserved["selection"]):
        raise ValueError("seeded exported selection changed")
    artifacts = _inspect_export_artifacts(root, compiled, selected, terminal)
    if (authorities() != before or source_report() != source or _read(terminal_path) != raw
            or inspect_seeded_export_stopped(request, order, reserved) != stopped):
        raise ValueError("seeded export evidence changed during reconciliation")
    report = dict(version="seeded-tpe-export-settlement-v1", run_id=root.name,
        phase="commit_uncertain" if uncommitted else phase, terminal_phase=phase,
        identity=selected["identity"], reservation_sha256=binding["reservation_sha256"],
        terminal_sha256=hashlib.sha256(raw).hexdigest(), stopped_receipt_sha256=stopped["receipt_sha256"],
        artifacts=artifacts, execution_seconds_observed=elapsed, execution_seconds_upper_bound=upper,
        charged_seconds=reserved["charged_seconds"] + upper,
        remaining_seconds=max(0., reserved["remaining_seconds"] - upper), reserved_epochs=terminal["reserved_epochs"],
        settlement_performed=True, publication_authorized=False)
    if _read_only:
        if before[-1]["run"].get(EXPORT_SETTLEMENT_FIELD) != report:
            raise ValueError("read-only seeded export inspection requires committed settlement")
        return report
    return _commit_report(repository, before, report, cancellation_token)


def _inspect_export_artifacts(root, compiled, selected, terminal):
    """Shared fixed-seed manifest/card checks; caller verifies authority and stop."""
    phase = terminal["phase"]
    number = selected["selected_trial"]
    paths = dict(model=f"seeded-tpe-delivery/trial-{number:03d}/onnx/blackbox_step.onnx",
                 checkpoint=f"seeded-tpe-delivery/trial-{number:03d}/cnn/cnn_field.pt",
                 report="seeded-tpe-delivery/report.json", base_card="seeded-tpe-delivery/card.json")
    artifacts = terminal["artifacts"]
    if not isinstance(artifacts, dict) or set(artifacts) != (set(paths) if phase == "exported" else set()):
        raise ValueError("seeded artifact manifest differs from export phase")
    def check_artifacts():
        for name, item in artifacts.items():
            if not isinstance(item, dict) or set(item) != {"path", "sha256"} or item["path"] != paths[name]:
                raise ValueError("seeded artifact path differs from selected candidate")
            path = root / item["path"]
            if (plain_path(io_path(path).resolve(strict=True)) != path
                    or not io_path(path).is_file() or io_path(path).stat().st_size > 1024 ** 3
                    or _sha256(path, compiled["context"]) != item["sha256"]):
                raise ValueError("seeded artifact bytes differ from committed manifest")
    check_artifacts()
    if phase == "exported":
        expected_hpo = dict(strategy="finite_tpe", repetitions=compiled["repetitions"], selected_trial=number,
            selection_value=selected["selection_value"], delivery_seed=selected["delivery_seed"],
            delivery_seed_validation_value=selected["selected_receipt"]["record"]["best_val_loss"],
            objective=selected["objective"], tie_break=selected["tie_break"], candidates=selected["candidates"],
            search_identity=selected["identity"], journal_sha256=selected["journal_sha256"], test_used_for_selection=False)
        for name in ("report", "base_card"):
            training = _decode(_read(root / paths[name])).get("training", {})
            if (training.get("hpo") != expected_hpo
                    or training.get("best_val_loss") != expected_hpo["delivery_seed_validation_value"]):
                raise ValueError("seeded report differs from fixed-seed selection")
    check_artifacts()
    return artifacts


def _commit_report(repository, before, report, cancellation_token):
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, before)
        saved = before[-1]["run"].get(EXPORT_SETTLEMENT_FIELD)
        if saved is not None and saved != report:
            raise ValueError("seeded export settlement conflicts with protected report")
        if saved is None:
            repository._upsert_run(connection, {**before[-1]["run"], EXPORT_SETTLEMENT_FIELD: report})
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("seeded_export_settlement_commit")
    return report


def settle_seeded_export_interrupted(repository, request, order, reserved, *, cancellation_token=None):
    """Account missing-terminal stopped attempts explicitly, never authorize files."""
    root, binding = export_binding(request, order, reserved)
    source_id = repository.get_run_with_order(root.name)["run"]["source_job_id"]
    target, terminal = root / "seeded-tpe-delivery", root / "seeded-tpe-delivery/terminal.json"
    def observe():
        if os.path.lexists(terminal):
            raise ValueError("interrupted seeded export requires absent terminal")
        records = capture_seeded_retry_chain(repository, root.parent, source_id, root.name,
                                         cancellation_token=cancellation_token, _contract=SEEDED_CONTRACT)
        value = records[-1]["run"].get(DELIVERY_FIELD)
        if records[-1]["order"] != order or value not in (reserved, {**reserved, "phase": "executing"}):
            raise ValueError("interrupted seeded export has no exact uncommitted claim")
        present = os.path.lexists(target)
        raw_reservation = None
        if value == reserved:
            if present:
                raise ValueError("unclaimed seeded export has unexpected target")
        elif present:
            if target.resolve(strict=True) != target or not target.is_dir():
                raise ValueError("interrupted seeded export target redirected")
            raw_reservation = _read(target / "reservation.json")
            if _decode(raw_reservation) != reserved:
                raise ValueError("interrupted seeded export reservation differs")
        return records, present, raw_reservation
    before, present, raw_reservation = observe()
    current = before[-1]["run"][DELIVERY_FIELD]
    stopped = inspect_seeded_export_stopped(request, order, reserved)
    def source_report():
        return inspect_delivery_source(repository, request, order, cancellation_token=cancellation_token,
                                    _delivery_claim=current)
    source = source_report()
    if (source != reserved["source"] or source["phase"] not in {"trials_completed", "delivery_ready"}
            or not all(_seconds(reserved.get(k)) for k in
                       ("charged_seconds", "remaining_seconds", "verification_elapsed_seconds"))
            or type(reserved.get("reserved_epochs")) is not int or reserved["reserved_epochs"] != source["reserved_epochs"]
            or not math.isclose(reserved["charged_seconds"], source["charged_seconds"] + reserved["verification_elapsed_seconds"], abs_tol=1e-9)
            or not math.isclose(reserved["remaining_seconds"], source["remaining_seconds"] - reserved["verification_elapsed_seconds"], abs_tol=1e-9)):
        raise ValueError("interrupted seeded export budget differs from verified source")
    compiled = prepare_seeded_tpe_order(order, root, root.name)
    selected = inspect_seeded_selection(compiled, expected_journal_sha256=source["journal_sha256"],
                                        timeout_seconds=compiled["timeout_seconds"], cancellation_token=cancellation_token)
    def stable(value):
        return {k: v for k, v in value.items() if k != "verification_elapsed_seconds"}
    if stable(selected) != stable(reserved["selection"]):
        raise ValueError("interrupted seeded export selection changed")
    if (observe() != (before, present, raw_reservation) or source_report() != source
            or inspect_seeded_export_stopped(request, order, reserved) != stopped):
        raise ValueError("interrupted seeded export evidence changed")
    upper = stopped["elapsed_seconds_upper_bound"]
    phase = "preclaim_stopped" if current == reserved else "export_interrupted" if present else "claimed_unstarted"
    report = dict(version="seeded-tpe-export-settlement-v1", run_id=root.name, phase=phase, terminal_phase=None,
        identity=selected["identity"], reservation_sha256=binding["reservation_sha256"], terminal_sha256=None,
        stopped_receipt_sha256=stopped["receipt_sha256"], artifacts={}, execution_seconds_observed=None,
        execution_seconds_upper_bound=upper, charged_seconds=reserved["charged_seconds"] + upper,
        remaining_seconds=max(0., reserved["remaining_seconds"] - upper), reserved_epochs=reserved["reserved_epochs"],
        settlement_performed=True, publication_authorized=False)
    return _commit_report(repository, before, report, cancellation_token)
