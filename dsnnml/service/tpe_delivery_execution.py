"""One-shot selected checkpoint export; not final Run publication."""

import copy
import hashlib
import json
import os
from dataclasses import replace
from pathlib import Path

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_execution import _sha256, execute_cnn_field
from dsnnml.service.node_runner import NodeRuntimeResources
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_checkpoint_import import import_tpe_checkpoint
from dsnnml.service.tpe_cnn_execution import _Deadline, _publish, _with_parameters
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_delivery_reservation import FIELD, _delivery_source, _multi_delivery_source
from dsnnml.service.tpe_journal import TPEProposalJournal, _bytes
from dsnnml.service.tpe_order_contract import CONTRACT, MULTI_CONTRACT
from dsnnml.service.tpe_selection import inspect_tpe_multi_selection, inspect_tpe_selection


def execute_reserved_tpe_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Claim once, import selected complete tensors, export without fitting.

    The owner must contain this worker, reconcile actual exit/elapsed time and
    separately publish the resulting artifacts. Exported files alone are not a
    successful Run. Failure leaves evidence and a consumed execution claim.
    """
    return _execute_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token, multi=False)


def execute_reserved_multi_tpe_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Internal vector export; ownership settlement/publication stay separate."""
    return _execute_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token, multi=True)


def _execute_delivery(repository, jobs_root, run_id, *, cancellation_token, multi):
    contract = MULTI_CONTRACT if multi else CONTRACT
    source_reader = _multi_delivery_source if multi else _delivery_source
    selector = inspect_tpe_multi_selection if multi else inspect_tpe_selection
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    ready = before["run"].get(FIELD) if isinstance(before, dict) else None
    if (not isinstance(ready, dict) or ready.get("phase") != "reserved"
            or ready.get("run_id") != run_id or before["run"].get("status") != "running"
            or before["run"].get("internal_execution_contract") != contract):
        raise OrderConflictError("TPE export requires its unused reserved delivery")
    workspace = Path(jobs_root).absolute() / run_id
    supervised = ("tpe_selection_settlement" in before["run"] or any(os.path.lexists(workspace / name)
                  for name in ("tpe-selection-start.json", "tpe-selection-export-budget.json")))
    budget = ready
    if supervised:
        from dsnnml.service.tpe_cancellation import DurableTPECancellation
        from dsnnml.service.tpe_export_supervision import (
            load_export_budget,
            load_export_reservation,
        )
        from dsnnml.service.tpe_selection_supervision import _request_for

        try:
            request = _request_for(workspace, before["order"])
            if multi or load_export_reservation(repository, request, before["order"]) != ready:
                raise ValueError("selection export lacks its original armed intent")
            budget = load_export_budget(repository, request, before["order"], ready)
            if DurableTPECancellation(repository, workspace.parent, run_id).is_requested:
                raise ValueError("selection export is canceled")
        except (ValueError, OSError) as error:
            raise OrderConflictError("selection export lacks its valid bound budget or intent") from error
    token = _Deadline(budget["remaining_seconds"], cancellation_token)
    token.raise_if_requested("tpe_before_export_claim")
    authorities = capture_delivery_authorities(repository, before, cancellation_token=token, _contract=contract)
    claimed = {**before, "run": {**before["run"], FIELD: {**ready, "phase": "executing"}}}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        if supervised and load_export_budget(repository, request, before["order"], ready) != budget:
            raise OrderConflictError("selection export budget changed before claim")
        repository._upsert_run(connection, claimed["run"])
        token.raise_if_requested("tpe_before_export_claim_commit")
    authorities = (*authorities[:-1], claimed)
    root = workspace / "tpe-delivery"
    root_created = False

    def check():
        token.raise_if_requested("tpe_export_authority")
        check_delivery_authorities(repository, authorities, cancellation_token=token)
        if supervised and load_export_budget(repository, request, before["order"], ready) != budget:
            raise ValueError("selection export budget changed during execution")

    def finish(phase, artifacts=None, error=None):
        if not root_created:
            raise ValueError("cannot settle files in an unclaimed delivery directory")
        elapsed = token.elapsed()
        if phase == "exported":
            check()
        terminal = {"version": "tpe-export-terminal-v1", "run_id": run_id, "phase": phase,
                    "reservation_sha256": hashlib.sha256(_bytes(ready)).hexdigest(),
                    "execution_elapsed_seconds": elapsed, "charged_seconds": budget["charged_seconds"] + elapsed,
                    "remaining_seconds": max(0., budget["remaining_seconds"] - elapsed),
                    "reserved_epochs": ready["reserved_epochs"], "artifacts": artifacts or {},
                    "error_type": type(error).__name__ if error else None, "publication_authorized": False}
        _publish(root / "terminal.json", terminal)
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, authorities)
            repository._upsert_run(connection, {**claimed["run"], FIELD: {**ready, **terminal}})
            token.raise_if_requested("tpe_before_export_settlement_commit")
        return terminal

    try:
        check()
        if root.resolve() != root:
            raise ValueError("TPE delivery workspace is redirected")
        root.mkdir(exist_ok=False)
        root_created = True
        _publish(root / "reservation.json", ready)
        spec, evidence = source_reader(repository, jobs_root, run_id, token)
        if evidence != ready["source"]:
            raise ValueError("TPE export source differs from reservation")
        selected = selector(spec["context"], spec["spec"],
            expected_journal_sha256=evidence["journal_sha256"], timeout_seconds=spec["timeout_seconds"],
            max_reserved_epochs=spec["max_reserved_epochs"])
        def stable(value):
            return {key: item for key, item in value.items() if key != "verification_elapsed_seconds"}
        if stable(selected) != stable(ready["selection"]):
            raise ValueError("TPE export selection changed")
        receipt = selected["selected_receipt"]
        number = selected["selected_trial"]
        journal = TPEProposalJournal(workspace / "tpe/journal", selected["identity"]).read()
        event = {**journal["state"]["history"][number - 1], "kind": "pending", "value": None}
        base = _with_parameters(spec["context"], receipt["record"]["parameters"])
        base = replace(base, execution_fingerprint=receipt["fingerprint"],
                       envelope=replace(base.envelope, execution_fingerprint=receipt["fingerprint"]))
        target = root / f"trial-{number:03d}"
        target.mkdir()
        contexts = [replace(base, runtime=NodeRuntimeResources.from_local_workspace(run_id, directory,
                    device="cpu", metadata={"defer_cnn_checkpoint_cleanup": True}))
                    for directory in (workspace / f"tpe/trial-{number:03d}", target)]
        import_tpe_checkpoint(selected["identity"], event, *contexts, expected=receipt["checkpoint"])
        check()
        result = execute_cnn_field(contexts[1], _require_completed=True)
        expected_mse = (selected["selection_values"]["validation_standardized_mse"] if multi
                        else selected["selection_value"])
        if (result.outputs["summary"]["resumed_from_epoch"] != receipt["record"]["parameters"]["epochs"]
                or result.outputs["summary"]["best_val_loss"] != expected_mse):
            raise ValueError("TPE exported model differs from selected completed candidate")
        objective_report = ({key: copy.deepcopy(selected[key]) for key in
                             ("objectives", "directions", "selection", "selection_values", "pareto_trials",
                              "candidate_groups")} if multi else
                            {"objective": selected["objective"], "selection_value": selected["selection_value"]})
        hpo = {"strategy": "finite_tpe_multi_objective" if multi else "finite_tpe",
               "selected_trial": number, **objective_report, "tie_break": selected["tie_break"],
               "test_used_for_selection": False, "search_identity": selected["identity"],
               "journal_sha256": selected["journal_sha256"], "spec": spec["spec"],
               "trials": [item["record"] for item in journal["state"]["receipts"]]}
        paths = dict(result.artifacts)
        for key, name in (("base_card", "card.json"), ("report", "report.json")):
            value = json.loads(Path(paths[key]).read_text(encoding="utf-8"))
            value["training"]["hpo"] = hpo
            if key == "base_card":
                value["artifacts"]["report"] = str(root / "report.json")
            _publish(root / name, value)
            paths[key] = str(root / name)
        if source_reader(repository, jobs_root, run_id, token)[1] != evidence:
            raise ValueError("TPE source changed during export")
        check()
        artifacts = {name: {"path": Path(path).relative_to(workspace).as_posix(),
                            "sha256": _sha256(Path(path), contexts[1])} for name, path in paths.items()}
        terminal = finish("exported", artifacts)
        return {"terminal": terminal, "artifacts": paths, "export_performed": True,
                "publication_performed": False}
    except Exception as error:
        try:
            finish("canceled" if isinstance(error, CancellationRequested) else "failed", error=error)
        except Exception as settlement_error:
            error.tpe_export_settlement_error = str(settlement_error)[:1000]
        raise
