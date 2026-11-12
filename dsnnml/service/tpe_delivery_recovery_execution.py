"""Single-use completed-model recovery export; not final publication or Run success."""

import copy
import hashlib
import json
import os
from pathlib import Path

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_execution import _sha256, execute_cnn_field
from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_cnn_execution import _Deadline, _publish
from dsnnml.service.tpe_delivery_audit import audit_scope, authorities_are_guarded
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_delivery_recovery import (
    FIELD,
    _load_prepared_delivery_recovery,
    _selected_context,
    load_multi_delivery_execution_prepared,
)
from dsnnml.service.tpe_journal import TPEProposalJournal, _bytes
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)


def execute_delivery_recovery(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    return _execute_delivery_recovery(repository, jobs_root, source_id, child_id,
                                      cancellation_token=cancellation_token, multi=False)


def execute_multi_delivery_recovery(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Export a proven complete vector-selected checkpoint without training."""
    return _execute_delivery_recovery(repository, jobs_root, source_id, child_id,
                                      cancellation_token=cancellation_token, multi=True)


def _execute_delivery_recovery(repository, jobs_root, source_id, child_id, *, cancellation_token, multi):
    """Consume prepared once, export without fitting, retain all prior costs."""
    from dsnnml.service.tpe_delivery_preparation_supervision import (
        _preparation_budget_snapshot,
        load_delivery_preparation_budget,
        load_multi_delivery_preparation_budget,
    )
    from dsnnml.service.tpe_delivery_recovery_supervision import (
        load_multi_recovery_export_prepared,
        load_recovery_export_prepared,
    )

    compile_order = prepare_multi_tpe_order if multi else prepare_tpe_order
    budget_reader = load_multi_delivery_preparation_budget if multi else load_delivery_preparation_budget
    owner_reader = load_multi_recovery_export_prepared if multi else load_recovery_export_prepared
    source = copy.deepcopy(repository.get_run_with_order(source_id))
    child = copy.deepcopy(repository.get_run_with_order(child_id))
    ready = child["run"].get(FIELD) if isinstance(child, dict) else None
    if (not isinstance(source, dict) or not isinstance(ready, dict) or ready.get("phase") != "prepared"
            or ready.get("source_run_id") != source_id or ready.get("child_run_id") != child_id
            or source["run"].get("status") != "failed" or child["run"].get("status") != "running"):
        raise OrderConflictError("delivery recovery execution requires its unused prepared state")
    workspace = Path(jobs_root).absolute() / child_id
    budget = _preparation_budget_snapshot(workspace, child["run"], ready)
    if multi and budget is ready:
        raise ValueError("multi recovery export requires supervised preparation budget")
    if budget["remaining_seconds"] <= 0:
        raise OrderConflictError("delivery recovery has no remaining effective budget")
    token = _Deadline(budget["remaining_seconds"], cancellation_token)
    request = None
    if budget is not ready:
        context = compile_order(child["order"], workspace, child_id)["context"]
        request = NodeExecutionRequest(f"{child_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
        if owner_reader(repository, request, child["order"]) != ready:
            raise ValueError("supervised export requires its owner-bound prepared snapshot")
    authorities = capture_delivery_authorities(repository, child, cancellation_token=token,
                                               _contract=MULTI_CONTRACT if multi else CONTRACT)
    if len(authorities) < 2 or authorities[-2] != source:
        raise ValueError("delivery recovery source authority changed")
    token.raise_if_requested("tpe_before_recovery_execution_claim")
    claimed = {**child, "run": {**child["run"], FIELD: {**ready, "phase": "executing"}}}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        repository._upsert_run(connection, claimed["run"])
    authorities = (*authorities[:-1], claimed)
    root = workspace / "tpe-delivery-recovery"
    started = False

    def check(point):
        token.raise_if_requested(point)
        check_delivery_authorities(repository, authorities)

    class ExecutionToken:
        def raise_if_requested(self, point):
            # Byte-snapshot polling keeps its deadline/cancellation check.
            # The snapshot verifies all ancestry on both sides; semantic
            # checkpoints and final publication CAS also retain full checks.
            # The lineage walker retains its own complete record comparisons;
            # keep its per-record poll deadline-only, as for byte snapshots.
            if (point in {"tpe_delivery_audit_snapshot", "tpe_delivery_lineage", "tpe_delivery_lineage_recheck"}
                    or authorities_are_guarded(repository, authorities)):
                token.raise_if_requested(point)
            else:
                check(point)

    @audit_scope
    def verify():
        if request is not None and budget_reader(repository, request, child["order"], ready,
                cancellation_token=ExecutionToken()) != budget:
            raise ValueError("delivery recovery effective preparation budget changed")
        prepared = (load_multi_delivery_execution_prepared(repository, jobs_root, source_id, child_id,
                     cancellation_token=ExecutionToken()) if multi else
                    _load_prepared_delivery_recovery(repository, jobs_root, source_id, child_id,
                     cancellation_token=ExecutionToken(), executing=True))
        if prepared != ready:
            raise ValueError("delivery recovery prepared evidence changed")

    def finish(phase, artifacts=None, error=None):
        if not started:
            raise ValueError("delivery recovery execution has no owned start snapshot")
        if phase == "exported":
            check("tpe_before_recovery_execution_receipt")
        elapsed = token.elapsed()
        terminal = {"version": "tpe-delivery-recovery-terminal-v1", "source_run_id": source_id, "child_run_id": child_id,
                    "phase": phase, "prepared_sha256": hashlib.sha256(_bytes(ready)).hexdigest(),
                    "execution_elapsed_seconds": elapsed, "charged_seconds": budget["charged_seconds"] + elapsed,
                    "remaining_seconds": max(0., budget["remaining_seconds"] - elapsed), "reserved_epochs": ready["reserved_epochs"],
                    "artifacts": artifacts or {}, "error_type": type(error).__name__ if error else None,
                    "publication_authorized": False}
        _publish(root / "execution-terminal.json", terminal)
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, authorities)
            repository._upsert_run(connection, {**claimed["run"], FIELD: {**ready, **terminal}})
        return terminal

    try:
        verify()
        target = workspace / ready["target_trial"]
        paths_to_create = [root / name for name in ("execution-prepared.json", "execution-terminal.json", "card.json", "report.json")]
        paths_to_create += [target / name for name in ("cnn", "onnx", "card.json")]
        if any(path.resolve() != path or os.path.lexists(path) for path in paths_to_create):
            raise ValueError("delivery recovery export will not overwrite existing or redirected artifacts")
        _publish(root / "execution-prepared.json", ready)
        started = True
        selected = ready["evidence"]["selection"]
        receipt = selected["selected_receipt"]
        context = _selected_context(child["order"], workspace.parent, child_id, target, receipt, ExecutionToken(), _multi=multi)
        result = execute_cnn_field(context, _require_completed=True)
        if (result.outputs["summary"]["resumed_from_epoch"] != receipt["record"]["parameters"]["epochs"]
                or result.outputs["summary"]["best_val_loss"] != (
                    selected["selection_values"]["validation_standardized_mse"] if multi else selected["selection_value"])):
            raise ValueError("delivery recovery exported a different selected model")
        spec = compile_order(child["order"], workspace, child_id)["spec"]
        journal = TPEProposalJournal(workspace.parent / ready["evidence"]["search_run_id"] / "tpe/journal", selected["identity"]).read()
        if journal["sha256"] != selected["journal_sha256"]:
            raise ValueError("delivery recovery source journal changed")
        objective_report = ({key: copy.deepcopy(selected[key]) for key in
                             ("objectives", "directions", "selection", "selection_values", "pareto_trials",
                              "candidate_groups")} if multi else
                            {"objective": selected["objective"], "selection_value": selected["selection_value"]})
        hpo = {"strategy": "finite_tpe_multi_objective" if multi else "finite_tpe",
               "selected_trial": selected["selected_trial"], **objective_report, "tie_break": selected["tie_break"],
               "test_used_for_selection": False, "search_identity": selected["identity"],
               "journal_sha256": selected["journal_sha256"], "spec": spec,
               "trials": [item["record"] for item in journal["state"]["receipts"]]}
        paths = dict(result.artifacts)
        for key, name in (("base_card", "card.json"), ("report", "report.json")):
            value = json.loads(Path(paths[key]).read_text(encoding="utf-8"))
            value["training"]["hpo"] = hpo
            if key == "base_card":
                value["artifacts"]["report"] = str(root / "report.json")
            _publish(root / name, value)
            paths[key] = str(root / name)
        verify()
        artifacts = {key: {"path": Path(path).relative_to(workspace).as_posix(), "sha256": _sha256(Path(path), context)}
                     for key, path in paths.items()}
        return {"terminal": finish("exported", artifacts), "artifacts": paths,
                "export_performed": True, "publication_performed": False}
    except Exception as error:
        try:
            finish("canceled" if isinstance(error, CancellationRequested) else "failed", error=error)
        except Exception as settlement_error:
            error.tpe_delivery_execution_settlement_error = str(settlement_error)[:1000]
        raise
