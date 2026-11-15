"""Pinned delivery recovery verification, reservation and import; never dispatch."""

import copy
import hashlib
import math
import time
from dataclasses import replace
from pathlib import Path

from dsnnml.service.node_runner import NodeExecutionRequest, NodeRuntimeResources
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_checkpoint_import import import_tpe_checkpoint
from dsnnml.service.tpe_cnn_evidence import cnn_progress
from dsnnml.service.tpe_cnn_execution import (
    _Deadline,
    _publish,
    _with_parameters,
    tpe_search_identity,
)
from dsnnml.service.tpe_delivery_audit import (
    audit_scope,
    authorities_are_guarded,
    reuse_delivery_evidence,
    reuse_multi_delivery_read,
    reuse_prepared_delivery,
)
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_export_supervision import (
    inspect_export_settlement,
    inspect_interrupted_export,
    inspect_multi_export_settlement,
    inspect_multi_interrupted_export,
    inspect_multi_uncommitted_export,
    inspect_uncommitted_export,
    load_export_reservation,
    load_multi_export_reservation,
)
from dsnnml.service.tpe_journal import TPEProposalJournal, _bytes
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)
from dsnnml.service.tpe_publication import (
    inspect_multi_publication_settlement,
    inspect_publication_settlement,
)
from dsnnml.service.tpe_retry_authority import _inspect_retry_lineage
from dsnnml.service.tpe_selection import inspect_tpe_multi_selection, inspect_tpe_selection

FIELD = "tpe_delivery_recovery"


def _source_bill_field(run):
    from dsnnml.service.linux_tpe_preexport import completed_training_gap

    if "tpe_finalization" in run:
        cost = run["tpe_finalization"]
        original = cost.get("before_run") if isinstance(cost, dict) else None
        contract = run.get("internal_execution_contract")
        selected_scalar = contract == CONTRACT and "tpe_selection_settlement" in run
        recovered_scalar = (contract == CONTRACT and FIELD in run and isinstance(cost, dict)
                            and isinstance(cost.get("supervision"), dict))
        if (not (contract == MULTI_CONTRACT or selected_scalar or recovered_scalar)
                or not isinstance(cost, dict) or cost.get("version") != "tpe-finalization-v1"
                or cost.get("phase") != "failed" or cost.get("run_success_authorized") is not False
                or not isinstance(original, dict) or "tpe_finalization" in original
                or original.get("internal_execution_contract") != contract
                or "tpe_completion" in run or "tpe_completion" in original
                or _source_bill_field(original) != "tpe_publication_settlement"
                or original.get("tpe_publication_settlement") != run.get("tpe_publication_settlement")):
            raise ValueError("delivery recovery requires a failed finalization source bill")
        # Routing only. Never refund final proof work by selecting publication
        # or the earlier selection bill; the closed inspector proves this cost.
        return "tpe_finalization"
    if "tpe_selection_settlement" in run:
        if run.get("internal_execution_contract") != CONTRACT:
            raise ValueError("interrupted selection recovery requires the scalar contract")
        bill = run["tpe_selection_settlement"]
        later = any(key in run for key in ("tpe_export_settlement", "tpe_publication", "tpe_publication_settlement"))
        if later:
            if (not isinstance(bill, dict) or bill.get("phase") != "selected"
                    or any(key in run for key in (FIELD, "tpe_recovery_export_settlement", "tpe_finalization", "tpe_completion"))):
                raise ValueError("selection recovery has ambiguous later delivery accounting")
            # Even a missing latest settlement must fail its own inspector,
            # never refund downstream work by choosing an older selection bill.
            return ("tpe_publication_settlement" if any(key in run for key in (
                "tpe_publication", "tpe_publication_settlement")) else "tpe_export_settlement")
        # Routing only: never fall back to the older, cheaper training bill.
        # The closed selection inspector must prove this bill before use.
        return "tpe_selection_settlement"
    if completed_training_gap(run):
        return "tpe_delivery_reservation" if "tpe_delivery_reservation" in run else "tpe_supervised_settlement"
    ledger = run.get("tpe_preparation_success")
    sealed = "tpe_preparation_success" in run
    if sealed and (not isinstance(ledger, dict) or not ledger
                   or not set(ledger) <= {"verification", "preparation"}
                   or not isinstance(run.get(FIELD), dict)):
        raise ValueError("invalid supervised recovery source ledger")
    recovery = FIELD in run
    if "tpe_preparation_settlement" in run:
        if (not recovery or any(key in run for key in ("tpe_export_settlement", "tpe_recovery_export_settlement",
                                                       "tpe_publication", "tpe_publication_settlement"))):
            raise ValueError("delivery recovery source has ambiguous preparation accounting")
        field = "tpe_preparation_settlement"
    elif ((recovery and "tpe_export_settlement" in run)
            or ("tpe_recovery_export_settlement" in run and not recovery)):
        raise ValueError("delivery recovery source has ambiguous export accounting")
    elif "tpe_publication" in run:
        field = "tpe_publication_settlement"
    else:
        field = "tpe_recovery_export_settlement" if recovery else "tpe_export_settlement"
    if sealed:
        versions = {"tpe_preparation_settlement": "tpe-preparation-settlement-v1",
                    "tpe_recovery_export_settlement": "tpe-recovery-export-settlement-v1",
                    "tpe_publication_settlement": "tpe-publication-settlement-v1"}
        latest = run.get(field)
        if (not isinstance(latest, dict) or latest.get("version") != versions.get(field)
                or latest.get("settlement_performed") is not True
                or (field == "tpe_preparation_settlement" and set(ledger) != {"verification"})
                or (field != "tpe_preparation_settlement" and "preparation" not in ledger)
                or ("tpe_publication_settlement" in run and "tpe_publication" not in run)):
            raise ValueError("supervised source effective-budget accounting requires its latest committed bill")
    # This is selection, not proof: inspect_delivery_recovery must revalidate
    # the selected historical ledger and real complete checkpoint before use.
    return field


def _selected_context(order, root, run_id, directory, receipt, token, *, _multi=False):
    base = (prepare_multi_tpe_order if _multi else prepare_tpe_order)(order, root / run_id, run_id)["context"]
    base = _with_parameters(base, receipt["record"]["parameters"])
    return replace(base, cancellation_token=token, execution_fingerprint=receipt["fingerprint"],
        envelope=replace(base.envelope, execution_fingerprint=receipt["fingerprint"]),
        runtime=NodeRuntimeResources.from_local_workspace(run_id, directory, device="cpu",
            metadata={"defer_cnn_checkpoint_cleanup": True}))


def load_prepared_delivery_recovery(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Reopen protected preparation and actual imported tensors without writes."""
    return _load_prepared_delivery_recovery(repository, jobs_root, source_id, child_id, cancellation_token=cancellation_token)


def _effective_import_budget(repository, root, record, reserved, token, *, _multi=False):
    from dsnnml.service.tpe_delivery_preparation_supervision import (
        _require_verification_seal,
        _verification_budget_snapshot,
        load_delivery_verification_budget,
        load_multi_delivery_verification_budget,
    )

    _require_verification_seal(root / record["run"]["job_id"], record["run"])
    budget = _verification_budget_snapshot(record["run"], reserved)
    if budget is reserved:
        return budget
    run_id = record["run"]["job_id"]
    context = (prepare_multi_tpe_order if _multi else prepare_tpe_order)(record["order"], root / run_id, run_id)["context"]
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    return (load_multi_delivery_verification_budget if _multi else load_delivery_verification_budget)(
        repository, request, record["order"], reserved, cancellation_token=token)


@reuse_prepared_delivery
def _load_prepared_delivery_recovery(repository, jobs_root, source_id, child_id, *, cancellation_token=None,
                                     executing=False, terminal=False, _historical=False):
    return _load_prepared_delivery(repository, jobs_root, source_id, child_id, cancellation_token=cancellation_token,
                                   executing=executing, terminal=terminal, _historical=_historical, multi=False)


@reuse_multi_delivery_read
def load_prepared_multi_delivery_recovery(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Read and numerically revalidate vector imported weights, without dispatch."""
    return _load_prepared_delivery(repository, jobs_root, source_id, child_id, cancellation_token=cancellation_token,
                                   executing=False, terminal=False, _historical=False, multi=True)


@reuse_multi_delivery_read
def load_multi_delivery_execution_prepared(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Reprove original imported tensors, binding any completed lifecycle first."""
    run = repository.get_run_with_order(child_id)["run"]
    phase = run.get(FIELD, {}).get("phase")
    closed_prepared = run.get("status") in {"failed", "canceled"} and phase == "prepared"
    if (run.get("status") not in {"running", "succeeded", "failed", "canceled"}
            or (not closed_prepared and phase not in {"executing", "exported", "failed", "canceled"})):
        raise ValueError("multi execution proof requires its running export lifecycle")
    if run["status"] != "running":
        from dsnnml.service.tpe_delivery_preparation_supervision import _frozen_closed_status

        _frozen_closed_status(repository, Path(jobs_root).absolute() / child_id,
                              repository.get_run_with_order(child_id), cancellation_token, _multi=True)
    return _load_prepared_delivery(repository, jobs_root, source_id, child_id, cancellation_token=cancellation_token,
        executing=phase == "executing", terminal=phase != "executing" and not closed_prepared,
        _historical=closed_prepared, multi=True)


def _load_prepared_delivery(repository, jobs_root, source_id, child_id, *, cancellation_token,
                            executing, terminal, _historical, multi):
    source_before = copy.deepcopy(repository.get_run_with_order(source_id))
    before = copy.deepcopy(repository.get_run_with_order(child_id))
    prepared = before["run"].get(FIELD) if isinstance(before, dict) else None
    phases = {"exported", "failed", "canceled"} if terminal else {"executing" if executing else "prepared"}
    if not isinstance(prepared, dict) or prepared.get("phase") not in phases or (terminal and executing):
        raise ValueError("delivery recovery requires a committed prepared state")
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                               _contract=MULTI_CONTRACT if multi else CONTRACT)
    if len(authorities) < 2 or authorities[-2] != source_before:
        raise ValueError("delivery recovery source authority changed")
    root = Path(jobs_root).absolute()
    if terminal:
        from dsnnml.service.tpe_delivery_recovery_supervision import (
            load_multi_recovery_export_prepared,
            load_recovery_export_prepared,
        )

        context = (prepare_multi_tpe_order if multi else prepare_tpe_order)(before["order"], root / child_id, child_id)["context"]
        request = NodeExecutionRequest(f"{child_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
        prepared = (load_multi_recovery_export_prepared if multi else load_recovery_export_prepared)(
            repository, request, before["order"])
    else:
        prepared = {**prepared, "phase": "prepared"}
    attempt = root / child_id / "tpe-delivery-recovery"
    raw = _read(attempt / "reservation.json")
    reserved = _decode(raw)
    if not isinstance(reserved, dict):
        raise ValueError("delivery recovery reservation snapshot invalid")
    def inspect():
        if multi:
            return inspect_multi_delivery_recovery(repository, root, source_id, child_id,
                                                   cancellation_token=cancellation_token)
        return inspect_delivery_recovery(repository, root, source_id, child_id, cancellation_token=cancellation_token,
                                          _historical=_historical)
    evidence = inspect()
    verification = reserved.get("verification_elapsed_seconds")
    preparation = prepared.get("preparation_elapsed_seconds")
    if (not _seconds(verification) or verification >= evidence["remaining_seconds"]
            or not _seconds(preparation) or preparation >= evidence["remaining_seconds"] - verification):
        raise ValueError("delivery recovery preparation accounting invalid")
    expected_reserved = {"version": "tpe-delivery-recovery-reservation-v1", "phase": "reserved",
        "source_run_id": source_id, "child_run_id": child_id, "recovery_authorized": False, "evidence": evidence,
        "verification_elapsed_seconds": verification, "charged_seconds": evidence["charged_seconds"] + verification,
        "remaining_seconds": evidence["remaining_seconds"] - verification, "reserved_epochs": evidence["reserved_epochs"]}
    if _bytes(reserved) != _bytes(expected_reserved):
        raise ValueError("delivery recovery reservation snapshot differs from source evidence")
    budget = _effective_import_budget(repository, root, before, reserved, cancellation_token, _multi=multi)
    if preparation >= budget["remaining_seconds"]:
        raise ValueError("delivery recovery import exceeds effective verification budget")
    selection = evidence["selection"]
    number, receipt = selection["selected_trial"], selection["selected_receipt"]
    journal = TPEProposalJournal(root / evidence["search_run_id"] / "tpe/journal", evidence["identity"]).read()
    if journal["sha256"] != selection["journal_sha256"]:
        raise ValueError("delivery recovery source journal changed")
    event = {**journal["state"]["history"][number - 1], "kind": "pending", "value": None}
    target = attempt / f"trial-{number:03d}"
    context = _selected_context(before["order"], root, child_id, target, receipt, cancellation_token, _multi=multi)
    imported = cnn_progress(evidence["identity"], event, context, attempt, expected=receipt["checkpoint"])
    expected = {**expected_reserved, "phase": "prepared",
                "imported_checkpoint": {**imported, "import_verified": True, "recovery_authorized": False},
                "target_trial": target.relative_to(root / child_id).as_posix(), "preparation_elapsed_seconds": preparation,
                "charged_seconds": budget["charged_seconds"] + preparation,
                "remaining_seconds": budget["remaining_seconds"] - preparation}
    if (imported["progress"]["completed_epoch"] != receipt["record"]["parameters"]["epochs"]
            or _bytes(expected) != _bytes(prepared)):
        raise ValueError("delivery recovery prepared state differs from actual imported checkpoint")
    if (inspect() != evidence
            or cnn_progress(evidence["identity"], event, context, attempt, expected=receipt["checkpoint"]) != imported
            or _read(attempt / "reservation.json") != raw or repository.get_run_with_order(child_id) != before
            or repository.get_run_with_order(source_id) != source_before):
        raise ValueError("delivery recovery prepared evidence changed during inspection")
    check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    return prepared


def reserve_delivery_recovery(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    return _reserve_delivery_recovery(repository, jobs_root, source_id, child_id,
                                      cancellation_token=cancellation_token, multi=False)


def reserve_multi_delivery_recovery(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Consume vector recovery verification once; no import or dispatch grant."""
    return _reserve_delivery_recovery(repository, jobs_root, source_id, child_id,
                                      cancellation_token=cancellation_token, multi=True)


def _reserve_delivery_recovery(repository, jobs_root, source_id, child_id, *, cancellation_token, multi):
    """Consume verification once and retain cumulative source cost; no dispatch."""
    started = time.monotonic()
    contract = MULTI_CONTRACT if multi else CONTRACT
    source = copy.deepcopy(repository.get_run_with_order(source_id))
    child = copy.deepcopy(repository.get_run_with_order(child_id))
    if (not isinstance(source, dict) or not isinstance(child, dict) or source_id == child_id
            or source["order"] != child["order"] or source["run"].get("status") != "failed"
            or child["run"].get("status") != "running" or child["run"].get("source_job_id") != source_id
            or any(item["run"].get("internal_execution_contract") != contract for item in (source, child))):
        raise ValueError("delivery recovery reservation requires a direct failed source and running child")
    prior = source["run"].get(_source_bill_field(source["run"]))
    if not isinstance(prior, dict) or not _seconds(prior.get("remaining_seconds")) or prior["remaining_seconds"] <= 0:
        raise ValueError("delivery recovery reservation requires a source bill with remaining budget")
    token = _Deadline(prior["remaining_seconds"], cancellation_token)
    token.started = started
    authorities = capture_delivery_authorities(repository, child, cancellation_token=token, _contract=contract)
    if len(authorities) < 2 or authorities[-2] != source:
        raise ValueError("delivery recovery source authority changed")
    token.raise_if_requested("tpe_before_delivery_recovery_claim")
    claim = {"version": "tpe-delivery-recovery-reservation-v1", "phase": "verifying",
             "source_run_id": source_id, "child_run_id": child_id, "recovery_authorized": False}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        if any(key in child["run"] for key in (FIELD, "tpe_recovery_reservation", "tpe_delivery_reservation", "tpe_publication")):
            raise OrderConflictError("delivery recovery opportunity already consumed")
        claimed = {**child, "run": {**child["run"], FIELD: claim}}
        repository._upsert_run(connection, claimed["run"])
    authorities = (*authorities[:-1], claimed)

    def settle(value):
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, authorities)
            repository._upsert_run(connection, {**claimed["run"], FIELD: value})

    try:
        evidence = (inspect_multi_delivery_recovery if multi else inspect_delivery_recovery)(
            repository, jobs_root, source_id, child_id, cancellation_token=token)
        token.raise_if_requested("tpe_before_delivery_recovery_reservation_commit")
        elapsed = time.monotonic() - started
        if not math.isfinite(elapsed) or elapsed < 0 or elapsed >= evidence["remaining_seconds"]:
            raise ValueError("delivery recovery verification exhausted or invalid time budget")
        reservation = {**claim, "phase": "reserved", "evidence": evidence, "verification_elapsed_seconds": elapsed,
                       "charged_seconds": evidence["charged_seconds"] + elapsed,
                       "remaining_seconds": evidence["remaining_seconds"] - elapsed,
                       "reserved_epochs": evidence["reserved_epochs"]}
        settle(reservation)
        return reservation
    except Exception as error:
        try:
            elapsed = time.monotonic() - started
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("invalid delivery recovery verification clock")
            settle({**claim, "phase": "verification_failed", "verification_elapsed_seconds": elapsed,
                    "error_type": type(error).__name__})
        except Exception as settlement_error:
            error.tpe_delivery_recovery_settlement_error = str(settlement_error)[:1000]
        raise


def prepare_delivery_recovery(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    return _prepare_delivery_recovery(repository, jobs_root, source_id, child_id,
                                      cancellation_token=cancellation_token, multi=False)


def prepare_multi_delivery_recovery(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """One-shot vector completed-checkpoint import; never train or dispatch."""
    return _prepare_delivery_recovery(repository, jobs_root, source_id, child_id,
                                      cancellation_token=cancellation_token, multi=True)


def _prepare_delivery_recovery(repository, jobs_root, source_id, child_id, *, cancellation_token, multi):
    """Import the selected completed checkpoint once, charging all preparation time."""
    source = copy.deepcopy(repository.get_run_with_order(source_id))
    child = copy.deepcopy(repository.get_run_with_order(child_id))
    from dsnnml.service.tpe_delivery_preparation_supervision import (
        _require_verification_seal,
        _verification_budget_snapshot,
    )

    ready = child["run"].get(FIELD) if isinstance(child, dict) else None
    if (not isinstance(source, dict) or not isinstance(ready, dict) or ready.get("phase") != "reserved"
            or ready.get("source_run_id") != source_id or ready.get("child_run_id") != child_id
            or source["run"].get("status") != "failed" or child["run"].get("status") != "running"):
        raise OrderConflictError("delivery recovery preparation requires its unused reservation")
    _require_verification_seal(Path(jobs_root).absolute() / child_id, child["run"])
    if "tpe_preparation_success" in child["run"] and (
            not isinstance(child["run"]["tpe_preparation_success"], dict)
            or set(child["run"]["tpe_preparation_success"]) != {"verification"}):
        raise OrderConflictError("import requires only the preceding verification success budget")
    budget = _verification_budget_snapshot(child["run"], ready)
    if budget["remaining_seconds"] <= 0:
        raise OrderConflictError("supervised verification has no remaining budget")
    token = _Deadline(budget["remaining_seconds"], cancellation_token)
    authorities = capture_delivery_authorities(repository, child, cancellation_token=token,
                                               _contract=MULTI_CONTRACT if multi else CONTRACT)
    if len(authorities) < 2 or authorities[-2] != source:
        raise ValueError("delivery recovery source authority changed")
    token.raise_if_requested("tpe_before_delivery_import_claim")
    claimed = {**child, "run": {**child["run"], FIELD: {**ready, "phase": "preparing"}}}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        repository._upsert_run(connection, claimed["run"])
    authorities = (*authorities[:-1], claimed)

    def check(point):
        token.raise_if_requested(point)
        check_delivery_authorities(repository, authorities)

    class ImportToken:
        def raise_if_requested(self, point):
            # Snapshot scans poll once per path/chunk. The snapshot itself pins
            # and rechecks its full lineage, so do not query every ancestor for
            # each byte-read poll as well. All semantic checkpoints and the
            # final import CAS still check the complete claimed ancestry.
            # Lineage walkers compare every captured record themselves. Their
            # per-record polls must not recursively requery the entire lineage.
            if (point in {"tpe_delivery_audit_snapshot", "tpe_delivery_lineage", "tpe_delivery_lineage_recheck"}
                    or authorities_are_guarded(repository, authorities)):
                token.raise_if_requested(point)
            else:
                check(point)

    def settle(value):
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, authorities)
            repository._upsert_run(connection, {**claimed["run"], FIELD: value})

    inspector = inspect_multi_delivery_recovery if multi else inspect_delivery_recovery

    @audit_scope
    def preflight():
        if _effective_import_budget(repository, Path(jobs_root).absolute(), claimed, ready, ImportToken(), _multi=multi) != budget:
            raise ValueError("delivery recovery effective verification budget changed")
        evidence = inspector(repository, jobs_root, source_id, child_id, cancellation_token=ImportToken())
        if evidence != ready["evidence"]:
            raise ValueError("delivery recovery evidence differs from reserved source")
        return evidence

    created = False
    try:
        # This scope closes before writing. Post-import verification below must
        # observe the new tree from scratch, never reuse a pre-write snapshot.
        evidence = preflight()
        root = Path(jobs_root).absolute()
        attempt = root / child_id / "tpe-delivery-recovery"
        if attempt.resolve() != attempt:
            raise ValueError("delivery recovery import workspace is redirected")
        check("tpe_before_delivery_import_directory")
        attempt.mkdir(exist_ok=False)
        created = True
        _publish(attempt / "reservation.json", ready)
        selected = evidence["selection"]
        receipt, number = selected["selected_receipt"], selected["selected_trial"]
        history = TPEProposalJournal(root / evidence["search_run_id"] / "tpe/journal", evidence["identity"]).read()["state"]["history"]
        event = {**history[number - 1], "kind": "pending", "value": None}
        target = attempt / f"trial-{number:03d}"
        target.mkdir(exist_ok=False)
        contexts = []
        checkpoint_id = evidence["checkpoint_run_id"]
        for run_id, order, directory in ((checkpoint_id, source["order"], root / checkpoint_id / evidence["source_checkpoint_path"]),
                                          (child_id, child["order"], target)):
            contexts.append(_selected_context(order, root, run_id, directory, receipt, ImportToken(), _multi=multi))
        imported = import_tpe_checkpoint(evidence["identity"], event, *contexts, expected=receipt["checkpoint"])
        if imported["progress"]["completed_epoch"] != receipt["record"]["parameters"]["epochs"]:
            raise ValueError("delivery recovery selected checkpoint is not complete")
        if inspector(repository, jobs_root, source_id, child_id, cancellation_token=ImportToken()) != evidence:
            raise ValueError("delivery recovery source changed during import")
        check("tpe_before_delivery_import_settlement")
        elapsed = token.elapsed()
        if elapsed >= budget["remaining_seconds"]:
            raise TimeoutError("delivery recovery import exhausted time")
        result = {**ready, "phase": "prepared", "imported_checkpoint": imported,
                  "target_trial": target.relative_to(root / child_id).as_posix(), "preparation_elapsed_seconds": elapsed,
                  "charged_seconds": budget["charged_seconds"] + elapsed, "remaining_seconds": budget["remaining_seconds"] - elapsed}
        settle(result)
        return result
    except Exception as error:
        try:
            elapsed = token.elapsed()
            settle({**ready, "phase": "preparation_failed", "preparation_elapsed_seconds": elapsed,
                    "charged_seconds": budget["charged_seconds"] + elapsed,
                    "remaining_seconds": max(0., budget["remaining_seconds"] - elapsed),
                    "artifacts_may_exist": created, "error_type": type(error).__name__})
        except Exception as settlement_error:
            error.tpe_delivery_import_settlement_error = str(settlement_error)[:1000]
        raise


@reuse_delivery_evidence
def inspect_delivery_recovery(repository, jobs_root, source_id, child_id, *, cancellation_token=None, _historical=False):
    return _inspect_delivery_recovery(repository, jobs_root, source_id, child_id,
        cancellation_token=cancellation_token, _historical=_historical, multi=False)


@reuse_multi_delivery_read
def inspect_multi_delivery_recovery(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Vector direct-lineage evidence; operation-local reuse, no execution grant."""
    historical = repository.get_run_with_order(child_id)["run"].get("status") in {"succeeded", "failed", "canceled"}
    return _inspect_delivery_recovery(repository, jobs_root, source_id, child_id,
        cancellation_token=cancellation_token, _historical=historical, multi=True)


def _inspect_delivery_recovery(repository, jobs_root, source_id, child_id, *, cancellation_token, _historical, multi):
    """Revalidate source bills and all completed candidates under direct lineage.

    This does not reserve time, register a Run, copy checkpoints, train or export.
    A later transaction owner must charge verification/import and claim dispatch.
    """
    root = Path(jobs_root).absolute()
    compile_order = prepare_multi_tpe_order if multi else prepare_tpe_order
    select = inspect_tpe_multi_selection if multi else inspect_tpe_selection
    contract = MULTI_CONTRACT if multi else CONTRACT

    def observe():
        records = _inspect_retry_lineage(repository, root, source_id, child_id, cancellation_token=cancellation_token,
                                          _historical=_historical, _contract=contract)
        forbidden = ("tpe_recovery_reservation", "tpe_delivery_reservation", "tpe_supervised_settlement",
                     "tpe_export_settlement", "tpe_selection_settlement")
        recovery = records[1]["run"].get(FIELD)
        # Publication rereads the completed import/export proof. This permits
        # observation only: reserve/import/export retain their single-use claims.
        exported_multi = (multi and isinstance(recovery, dict) and recovery.get("phase") == "exported"
                          and recovery.get("source_run_id") == source_id
                          and recovery.get("child_run_id") == child_id)
        if not _historical and not exported_multi:
            forbidden += ("tpe_publication", "tpe_publication_settlement")
        if any(key in records[1]["run"] for key in forbidden):
            raise ValueError("delivery recovery child already consumed an execution opportunity")
        return records

    before = observe()
    authorities = capture_delivery_authorities(repository, before[1], cancellation_token=cancellation_token,
                                               _contract=contract)
    if len(authorities) < 2 or authorities[-2] != before[0]:
        raise ValueError("delivery recovery source authority changed")
    source = before[0]
    if multi:
        from dsnnml.service.tpe_delivery_preparation_supervision import _closed_stage_status

        _closed_stage_status(root / source_id, source)
    order = source["order"]
    prepared = compile_order(order, root / source_id, source_id)
    context = prepared["context"]
    context.cancellation_token = cancellation_token
    request = NodeExecutionRequest(f"{source_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    bill_field = _source_bill_field(source["run"])

    def inspect_bill():
        if bill_field == "tpe_selection_settlement":
            from dsnnml.service.tpe_selection_supervision import inspect_closed_selection_failure

            saved = source["run"][bill_field]
            report = inspect_closed_selection_failure(repository, root, source_id, cancellation_token=cancellation_token)
            if (multi or report["bill_sha256"] != hashlib.sha256(_bytes(saved)).hexdigest()
                    or any(report[key] != saved[key] for key in ("charged_seconds", "remaining_seconds", "reserved_epochs"))):
                raise ValueError("selection recovery differs from its original closed bill")
            if report["remaining_seconds"] <= 0:
                raise ValueError("delivery recovery has no remaining time")
            return ("selection_failure" if saved["phase"] == "failed" else "selection_interruption"), saved
        if bill_field in {"tpe_supervised_settlement", "tpe_delivery_reservation"}:
            from dsnnml.service.linux_tpe_preexport import inspect_closed_preexport_failure

            saved = source["run"][bill_field]
            report = inspect_closed_preexport_failure(repository, root, source_id, cancellation_token=cancellation_token)
            if (multi or report["bill_sha256"] != hashlib.sha256(_bytes(saved)).hexdigest()
                    or any(report[key] != saved[key] for key in ("charged_seconds", "remaining_seconds", "reserved_epochs"))):
                raise ValueError("preexport recovery differs from original completed training")
            if report["remaining_seconds"] <= 0:
                raise ValueError("delivery recovery has no remaining time")
            return "preexport", saved
        if bill_field == "tpe_finalization":
            from dsnnml.service.tpe_completion import (
                inspect_closed_multi_finalization_failure,
                inspect_closed_tpe_finalization_failure,
            )

            saved = source["run"][bill_field]
            report = (inspect_closed_multi_finalization_failure if multi else inspect_closed_tpe_finalization_failure)(
                repository, root, source_id, cancellation_token=cancellation_token)
            if (report["phase"] != "failed" or report["finalization_sha256"] != hashlib.sha256(_bytes(saved)).hexdigest()
                    or any(report[key] != saved[key] for key in ("charged_seconds", "remaining_seconds", "reserved_epochs"))):
                raise ValueError("finalization recovery budget differs from closed evidence")
            if report["remaining_seconds"] <= 0:
                raise ValueError("delivery recovery has no remaining time")
            return "finalization", saved
        if bill_field == "tpe_preparation_settlement":
            from dsnnml.service.tpe_delivery_preparation_supervision import (
                inspect_closed_delivery_preparation,
                inspect_closed_multi_delivery_preparation,
            )

            saved = source["run"].get(bill_field)
            report = {**(inspect_closed_multi_delivery_preparation if multi else inspect_closed_delivery_preparation)(
                         repository, request, order,
                         cancellation_token=cancellation_token), "settlement_performed": False}
            kind = "preparation"
        elif bill_field == "tpe_publication_settlement":
            saved = source["run"].get("tpe_publication_settlement")
            if not isinstance(saved, dict):
                raise ValueError("delivery recovery requires persisted publication settlement")
            mode = "uncommitted" if saved.get("phase") == "commit_uncertain" else saved.get("phase")
            report = (inspect_multi_publication_settlement if multi else inspect_publication_settlement)(
                repository, request, order, mode=mode, cancellation_token=cancellation_token)
            kind = "publication"
        elif bill_field == "tpe_recovery_export_settlement":
            from dsnnml.service.tpe_delivery_recovery_supervision import (
                inspect_multi_recovery_export_settlement,
                inspect_recovery_export_settlement,
            )

            saved = source["run"].get(bill_field)
            if not isinstance(saved, dict):
                raise ValueError("delivery recovery requires persisted recovery export settlement")
            mode = ("interrupted" if saved.get("phase") == "interrupted" else
                    "uncommitted" if saved.get("phase") == "commit_uncertain" else "complete")
            report = (inspect_multi_recovery_export_settlement if multi else inspect_recovery_export_settlement)(
                repository, request, order, mode=mode, cancellation_token=cancellation_token)
            kind = "recovery_export"
        else:
            saved = source["run"].get("tpe_export_settlement")
            if not isinstance(saved, dict):
                raise ValueError("delivery recovery requires persisted export settlement")
            inspectors = ((inspect_multi_interrupted_export, inspect_multi_uncommitted_export, inspect_multi_export_settlement)
                          if multi else (inspect_interrupted_export, inspect_uncommitted_export, inspect_export_settlement))
            inspector = inspectors[0] if saved.get("phase") == "interrupted" else (
                inspectors[1] if saved.get("phase") == "commit_uncertain" else inspectors[2])
            report = inspector(repository, request, order, cancellation_token=cancellation_token)
            kind = "export"
        if {**report, "settlement_performed": True} != saved:
            raise ValueError("delivery recovery cumulative bill differs from current evidence")
        if multi and saved.get("phase") not in {"failed", "interrupted", "commit_uncertain"}:
            raise ValueError("multi recovery requires explicit failed delivery evidence")
        if report["remaining_seconds"] <= 0:
            raise ValueError("delivery recovery has no remaining time")
        return kind, saved

    kind, bill = inspect_bill()

    def source_selection():
        checkpoint_id = source_id
        if kind in {"selection_interruption", "selection_failure"}:
            from dsnnml.service.tpe_delivery_reservation import _delivery_source

            _, training = _delivery_source(repository, root, source_id, cancellation_token, _historical=True)
            if hashlib.sha256(_bytes(training)).hexdigest() != bill["source_sha256"]:
                raise ValueError("selection recovery training source changed")
            selected = select(context, prepared["spec"], expected_journal_sha256=training["journal_sha256"],
                              timeout_seconds=prepared["timeout_seconds"], max_reserved_epochs=prepared["max_reserved_epochs"])
            expected = {key: value for key, value in selected.items() if key != "verification_elapsed_seconds"}
            snapshot, search_id = bill, source_id
            path = f"tpe/trial-{expected['selected_trial']:03d}"
        elif kind == "preexport":
            selected = (bill["selection"] if bill_field == "tpe_delivery_reservation" else
                        select(context, prepared["spec"], expected_journal_sha256=bill["journal_sha256"],
                               timeout_seconds=prepared["timeout_seconds"], max_reserved_epochs=prepared["max_reserved_epochs"]))
            expected = {key: value for key, value in selected.items() if key != "verification_elapsed_seconds"}
            snapshot, search_id = bill, source_id
            path = f"tpe/trial-{expected['selected_trial']:03d}"
        elif kind == "preparation":
            snapshot = bill
            inherited = snapshot["source_evidence"]
            expected = inherited["selection"]
            search_id = inherited["search_run_id"]
            checkpoint_id = inherited["checkpoint_run_id"]
            path = inherited["source_checkpoint_path"]
        elif FIELD in source["run"]:
            from dsnnml.service.tpe_delivery_recovery_supervision import (
                load_multi_recovery_export_prepared,
                load_recovery_export_prepared,
            )

            snapshot = (load_multi_recovery_export_prepared if multi else load_recovery_export_prepared)(
                repository, request, order)
            expected = snapshot["evidence"]["selection"]
            search_id = snapshot["evidence"]["search_run_id"]
            path = f"tpe-delivery-recovery/trial-{expected['selected_trial']:03d}"
            if snapshot["target_trial"] != path:
                raise ValueError("delivery recovery source checkpoint path differs from selected trial")
        else:
            snapshot = (load_multi_export_reservation if multi else load_export_reservation)(repository, request, order)
            expected = {key: value for key, value in snapshot["selection"].items() if key != "verification_elapsed_seconds"}
            search_id = source_id
            path = f"tpe/trial-{expected['selected_trial']:03d}"
            if snapshot["source"]["journal_sha256"] != expected["journal_sha256"]:
                raise ValueError("delivery recovery source selection journal differs")
        ancestor_ids = [record["run"]["job_id"] for record in authorities[:-1]]
        if (search_id not in ancestor_ids or checkpoint_id not in ancestor_ids
                or ancestor_ids.index(search_id) > ancestor_ids.index(checkpoint_id)
                or path not in (f"tpe/trial-{expected['selected_trial']:03d}",
                                f"tpe-delivery-recovery/trial-{expected['selected_trial']:03d}")
                or (kind == "preparation" and checkpoint_id == source_id)):
            raise ValueError("delivery recovery search or checkpoint origin is not a valid ancestor")
        return snapshot, expected, search_id, checkpoint_id, path

    source_snapshot, expected_selection, search_id, checkpoint_id, source_path = source_selection()
    search = compile_order(order, root / search_id, search_id)
    search["context"].cancellation_token = cancellation_token
    selection = select(search["context"], search["spec"],
        expected_journal_sha256=expected_selection["journal_sha256"], timeout_seconds=search["timeout_seconds"],
        max_reserved_epochs=search["max_reserved_epochs"])
    stable_selection = {key: value for key, value in selection.items() if key != "verification_elapsed_seconds"}
    if stable_selection != expected_selection:
        raise ValueError("delivery recovery selected candidate changed")
    journal = TPEProposalJournal(root / search_id / "tpe/journal", selection["identity"]).read()
    if journal["sha256"] != selection["journal_sha256"]:
        raise ValueError("delivery recovery search journal changed")
    receipt, number = selection["selected_receipt"], selection["selected_trial"]
    event = {**journal["state"]["history"][number - 1], "kind": "pending", "value": None}
    source_context = _selected_context(order, root, checkpoint_id, root / checkpoint_id / source_path, receipt,
                                       cancellation_token, _multi=multi)
    progress = cnn_progress(selection["identity"], event, source_context, (root / checkpoint_id / source_path).parent,
                           expected=receipt["checkpoint"])
    child = compile_order(order, root / child_id, child_id)
    child["context"].cancellation_token = cancellation_token
    identity, _ = tpe_search_identity(child["context"], child["spec"], child["timeout_seconds"], child["max_reserved_epochs"])
    if (identity != selection["identity"] or observe() != before or inspect_bill() != (kind, bill)
            or source_selection() != (source_snapshot, expected_selection, search_id, checkpoint_id, source_path)
            or cnn_progress(selection["identity"], event, source_context, (root / checkpoint_id / source_path).parent,
                            expected=receipt["checkpoint"]) != progress):
        raise ValueError("delivery recovery authority or source evidence changed")
    check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
    return {"version": "tpe-delivery-recovery-evidence-v1", "source_run_id": source_id, "child_run_id": child_id,
            "search_run_id": search_id, "checkpoint_run_id": checkpoint_id, "source_checkpoint_path": source_path,
            "identity": identity, "order_fingerprint": prepared["order_fingerprint"], "bill_kind": kind,
            "bill_sha256": hashlib.sha256(_bytes(bill)).hexdigest(), "charged_seconds": bill["charged_seconds"],
            "remaining_seconds": bill["remaining_seconds"], "reserved_epochs": bill["reserved_epochs"],
            "selection": stable_selection, "recovery_authorized": False, "training_performed": False,
            "pending_checks": ["verification_and_import_budget_reservation", "checkpoint_import", "dispatch_recheck"]}
