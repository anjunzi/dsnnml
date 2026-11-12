"""Consume a fixed-seed delivery reservation; export without optimizer updates."""

import copy
import hashlib
import json
import math
from dataclasses import replace
from pathlib import Path

from dsnnml._paths import io_path, plain_path
from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_execution import _sha256, execute_cnn_field
from dsnnml.service.node_runner import NodeExecutionRequest, NodeRuntimeResources
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_attempt_evidence import _seconds
from dsnnml.service.tpe_checkpoint_import import import_tpe_checkpoint
from dsnnml.service.tpe_cnn_execution import _Deadline, _publish
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT, prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_authority import capture_seeded_retry_chain
from dsnnml.service.tpe_seed_delivery_source import (
    RECOVERY_FIELD,
    delivery_source_bill,
    inspect_delivery_source,
)
from dsnnml.service.tpe_seed_retry_plan import open_seeded_search, seeded_candidate_context
from dsnnml.service.tpe_seed_selection import inspect_seeded_selection
from dsnnml.service.tpe_seed_settlement import DELIVERY_FIELD


def execute_seeded_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Trusted worker operation, not process supervision or public publication.

    An existing/partial target is never reused. A failed claim remains consumed;
    exported artifacts require separate stopped-owner reconciliation/publication.
    """
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    ready = before["run"].get(DELIVERY_FIELD) if isinstance(before, dict) else None
    if not isinstance(ready, dict) or ready.get("phase") != "reserved" or ready.get("run_id") != run_id:
        raise OrderConflictError("seeded export requires unused reserved delivery")
    bill = delivery_source_bill(before["run"])
    expected_phase = "delivery_ready" if RECOVERY_FIELD in before["run"] else "trials_completed"
    if (ready.get("source") != bill or not isinstance(bill, dict) or bill.get("phase") != expected_phase
            or ready.get("delivery_authorized") is not False
            or not all(_seconds(ready.get(k)) for k in ("charged_seconds", "remaining_seconds", "verification_elapsed_seconds"))
            or not 0 < ready["remaining_seconds"] <= 3600
            or not math.isclose(ready["charged_seconds"], bill["charged_seconds"] + ready["verification_elapsed_seconds"], abs_tol=1e-9)
            or not math.isclose(ready["remaining_seconds"], bill["remaining_seconds"] - ready["verification_elapsed_seconds"], abs_tol=1e-9)
            or type(ready.get("reserved_epochs")) is not int or ready["reserved_epochs"] != bill["reserved_epochs"]):
        raise ValueError("seeded export reservation differs from supervised budget")
    token = _Deadline(ready["remaining_seconds"], cancellation_token)
    workspace = Path(jobs_root).absolute() / run_id
    authorities = capture_seeded_retry_chain(repository, workspace.parent, before["run"]["source_job_id"], run_id,
                                         cancellation_token=token, _contract=SEEDED_CONTRACT)
    if authorities[-1] != before:
        raise ValueError("seeded export authority changed before claim")
    claim = {**ready, "phase": "executing"}
    claimed = {**before, "run": {**before["run"], DELIVERY_FIELD: claim}}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        repository._upsert_run(connection, claimed["run"])
        token.raise_if_requested("seeded_export_claim_commit")
    authorities = [*authorities[:-1], claimed]
    root = workspace / "seeded-tpe-delivery"
    root_created = False

    def finish(phase, artifacts=None, error=None):
        if not root_created:
            raise ValueError("seeded export target was not created by this claim")
        elapsed = token.elapsed()
        terminal = dict(version="seeded-tpe-export-terminal-v1", run_id=run_id, phase=phase,
            reservation_sha256=hashlib.sha256(_bytes(ready)).hexdigest(), execution_elapsed_seconds=elapsed,
            charged_seconds=ready["charged_seconds"] + elapsed,
            remaining_seconds=max(0., ready["remaining_seconds"] - elapsed), reserved_epochs=ready["reserved_epochs"],
            artifacts=artifacts or {}, error_type=type(error).__name__ if error else None, publication_authorized=False)
        _publish(root / "terminal.json", terminal)
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, authorities)
            repository._upsert_run(connection, {**claimed["run"], DELIVERY_FIELD: {**ready, **terminal}})
            if error is None:
                token.raise_if_requested("seeded_export_terminal_commit")
        return terminal

    try:
        if plain_path(io_path(root).resolve()) != root:
            raise ValueError("seeded export target redirected")
        io_path(root).mkdir(exist_ok=False)
        root_created = True
        _publish(root / "reservation.json", ready)
        compiled = prepare_seeded_tpe_order(before["order"], workspace, run_id)
        compiled["context"].cancellation_token = token
        context = compiled["context"]
        request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
        def verify():
            source = inspect_delivery_source(repository, request, before["order"],
                                         cancellation_token=token, _delivery_claim=claim)
            if source != bill:
                raise ValueError("seeded export source differs from reservation")
            token.raise_if_requested("seeded_export_selection")
            selection = inspect_seeded_selection(compiled, expected_journal_sha256=bill["journal_sha256"],
                timeout_seconds=token.seconds - token.elapsed(), cancellation_token=token)
            def stable(value):
                return {k: v for k, v in value.items() if k != "verification_elapsed_seconds"}
            if stable(selection) != stable(ready["selection"]):
                raise ValueError("seeded export selection changed")
            return selection
        selected = verify()
        paths, artifacts = _export_selected_seed(compiled, root, selected, token, verify)
        return dict(terminal=finish("exported", artifacts), artifacts=paths,
                    export_performed=True, publication_performed=False)
    except Exception as error:
        try:
            finish("canceled" if isinstance(error, CancellationRequested) else "failed", error=error)
        except Exception as settlement_error:
            error.seeded_export_settlement_error = str(settlement_error)[:1000]
        raise


def _export_selected_seed(compiled, root, selected, token, verify):
    """Shared numerical export; caller owns claims and revalidation, not a permit."""
    workspace = compiled["context"].runtime.local_workspace()
    run_id = compiled["context"].runtime.run_id
    search = open_seeded_search(compiled)
    history = search.read()["state"]["history"]
    prior = 0
    for index, event in enumerate(history):
        if event["kind"] != "completed":
            continue
        pending = {**event, "kind": "pending", "value": None}
        journal = search._candidate([*history[:index], pending], prior)
        if event["number"] == selected["selected_candidate_number"]:
            break
        prior = journal.read()["reserved_epochs"]
    else:
        raise ValueError("selected seeded candidate is absent")
    source_context = seeded_candidate_context(compiled, journal, selected["delivery_seed"])
    target = root / f"trial-{selected['selected_trial']:03d}"
    io_path(target).mkdir()
    target_context = replace(source_context, runtime=NodeRuntimeResources.from_local_workspace(run_id, target,
                             device="cpu", metadata={"defer_cnn_checkpoint_cleanup": True}))
    receipt = selected["selected_receipt"]
    import_tpe_checkpoint(selected["selected_seed_identity"], pending, source_context, target_context,
                          expected=receipt["checkpoint"])
    token.raise_if_requested("seeded_before_completed_export")
    result = execute_cnn_field(target_context, _require_completed=True)
    summary = result.outputs["summary"]
    if (summary["resumed_from_epoch"] != receipt["record"]["parameters"]["epochs"]
            or summary["best_val_loss"] != receipt["record"]["best_val_loss"]):
        raise ValueError("seeded export differs from fixed seed checkpoint")
    hpo = dict(strategy="finite_tpe", repetitions=compiled["repetitions"],
        selected_trial=selected["selected_trial"], selection_value=selected["selection_value"],
        delivery_seed=selected["delivery_seed"], delivery_seed_validation_value=receipt["record"]["best_val_loss"],
        objective=selected["objective"], tie_break=selected["tie_break"], candidates=selected["candidates"],
        search_identity=selected["identity"], journal_sha256=selected["journal_sha256"], test_used_for_selection=False)
    paths = dict(result.artifacts)
    for key, name in (("base_card", "card.json"), ("report", "report.json")):
        value = json.loads(io_path(paths[key]).read_text(encoding="utf-8"))
        value["training"]["hpo"] = hpo
        if key == "base_card":
            value["artifacts"]["report"] = str(root / "report.json")
        _publish(root / name, value)
        paths[key] = str(root / name)
    verify()
    artifacts = {name: {"path": Path(path).relative_to(workspace).as_posix(),
                        "sha256": _sha256(Path(path), target_context)} for name, path in paths.items()}
    return paths, artifacts

