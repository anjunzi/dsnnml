"""Single-use import preparation, preceding the future actual retry dispatcher."""

import copy
import os
from dataclasses import replace
from pathlib import Path

from dsnnml.service.node_runner import NodeRuntimeResources
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_checkpoint_import import import_tpe_checkpoint
from dsnnml.service.tpe_cnn_execution import _Deadline, _with_parameters
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_journal import TPEProposalJournal
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)
from dsnnml.service.tpe_retry_plan import plan_multi_tpe_retry, plan_tpe_retry
from dsnnml.service.tpe_retry_reservation import FIELD


def _stable(plan):
    return {key: value for key, value in plan.items()
            if key not in {"verification_elapsed_seconds", "remaining_seconds_after_verification"}}


def prepare_tpe_retry_dispatch(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Consume a reserved preparation once, pin imports and charge their time.

    `prepared` is not a reusable execution token. Actual execution must consume
    a separate transaction state and recheck ownership/remaining time. Crashes
    retain `preparing`; no automatic cleanup or retry can reset this gate.
    """
    return _prepare_retry(repository, jobs_root, source_id, child_id,
                          cancellation_token=cancellation_token, multi=False)


def prepare_multi_tpe_retry_dispatch(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Import vector candidates once from an owned verified plan, never train."""
    return _prepare_retry(repository, jobs_root, source_id, child_id,
                          cancellation_token=cancellation_token, multi=True)


def _prepare_retry(repository, jobs_root, source_id, child_id, *, cancellation_token, multi):
    compiler = prepare_multi_tpe_order if multi else prepare_tpe_order
    planner = plan_multi_tpe_retry if multi else plan_tpe_retry
    source = copy.deepcopy(repository.get_run_with_order(source_id))
    child = copy.deepcopy(repository.get_run_with_order(child_id))
    reservation = child["run"].get(FIELD) if isinstance(child, dict) else None
    if (not isinstance(reservation, dict) or reservation.get("phase") != "reserved"
            or reservation.get("source_run_id") != source_id or reservation.get("child_run_id") != child_id
            or child["run"].get("status") != "running" or not isinstance(source, dict)
            or source["run"].get("status") != "failed"):
        raise OrderConflictError("TPE preparation requires its unused reserved direct retry")
    from dsnnml.service.tpe_retry_preparation_supervision import (
        _verification_budget_snapshot,
        load_multi_retry_verification_budget,
        load_retry_verification_budget,
    )
    budget_loader = load_multi_retry_verification_budget if multi else load_retry_verification_budget

    workspace = Path(jobs_root).absolute() / child_id
    if ("tpe_retry_preparation_settlement" in child["run"]
            or os.path.lexists(workspace / "tpe-retry-preparation-exit.json")):
        raise OrderConflictError("TPE import already has stopped preparation evidence")
    budget = _verification_budget_snapshot(workspace, child["run"], reservation)
    if multi and budget is reservation:
        raise OrderConflictError("vector import requires its owned verification seal")
    if budget["remaining_seconds"] <= 0:
        raise OrderConflictError("supervised training verification has no remaining budget")
    token = _Deadline(budget["remaining_seconds"], cancellation_token)
    token.raise_if_requested("tpe_before_preparation_claim")
    authorities = capture_delivery_authorities(repository, child, cancellation_token=token,
                                                _contract=MULTI_CONTRACT if multi else CONTRACT)
    if len(authorities) < 2 or authorities[-2] != source:
        raise ValueError("training preparation source authority changed")
    claim = {**reservation, "phase": "preparing"}
    claimed = {**child, "run": {**child["run"], FIELD: claim}}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        repository._upsert_run(connection, claimed["run"])
    authorities = (*authorities[:-1], claimed)

    def settle(value):
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, authorities)
            repository._upsert_run(connection, {**claimed["run"], FIELD: value})

    try:
        request = None
        if budget is not reservation:
            from dsnnml.service.node_runner import NodeExecutionRequest

            context = compiler(child["order"], workspace, child_id)["context"]
            request = NodeExecutionRequest(f"{child_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
            if budget_loader(repository, request, child["order"], reservation, cancellation_token=token) != budget:
                raise ValueError("training import verification budget changed")
        plan = planner(repository, jobs_root, source_id, child_id, cancellation_token=token)
        if _stable(plan) != _stable(reservation["plan"]):
            raise ValueError("TPE source differs from reserved numerical plan")
        root = Path(jobs_root).absolute()
        numeric_id = plan["authority"].get("checkpoint_source_run_id", source_id)
        if numeric_id not in {item["run"]["job_id"] for item in authorities[:-1]}:
            raise ValueError("TPE import numerical source is outside its pinned ancestry")
        source_base = compiler(source["order"], root / numeric_id, numeric_id)["context"]
        target_base = compiler(child["order"], root / child_id, child_id)["context"]
        target_attempt = root / child_id / "tpe"
        if target_attempt.resolve() != target_attempt:
            raise ValueError("TPE preparation target is redirected")
        token.raise_if_requested("tpe_before_import_directory")
        target_attempt.mkdir(exist_ok=False)
        imported = []
        for item in plan["candidates"]:
            number, candidate = item["number"], item["candidate"]
            contexts = []
            for base, run_id in ((source_base, numeric_id), (target_base, child_id)):
                directory = root / run_id / f"tpe/trial-{number + 1:03d}"
                if run_id == child_id:
                    directory.mkdir(exist_ok=False)
                context = _with_parameters(base, candidate["parameters"])
                contexts.append(replace(context, cancellation_token=token,
                    execution_fingerprint=candidate["fingerprint"],
                    envelope=replace(context.envelope, execution_fingerprint=candidate["fingerprint"]),
                    runtime=NodeRuntimeResources.from_local_workspace(run_id, directory, device="cpu",
                        metadata={"defer_cnn_checkpoint_cleanup": True})))
            # Preserve the exact committed suggestion identity and choices.
            event = TPEProposalJournal(root / numeric_id / "tpe/journal", plan["authority"]["identity"]).read()[
                "state"]["history"][number]
            event = {**event, "kind": "pending", "value": None}
            imported.append(import_tpe_checkpoint(plan["authority"]["identity"], event, *contexts,
                                                   expected=item["checkpoint"]))
        inherited = TPEProposalJournal(root / numeric_id / "tpe/journal", plan["authority"]["identity"]).inherit_to(
            target_attempt / "journal", expected_sha256=plan["authority"]["journal_sha256"], cancellation_token=token)
        if _stable(planner(repository, jobs_root, source_id, child_id, cancellation_token=token)) != _stable(plan):
            raise ValueError("TPE source changed during preparation")
        if request is not None and budget_loader(repository, request, child["order"], reservation,
                                                                  cancellation_token=token) != budget:
            raise ValueError("training verification budget changed during import")
        token.raise_if_requested("tpe_before_preparation_settlement")
        elapsed = token.elapsed()
        if elapsed >= token.seconds:
            raise TimeoutError("TPE preparation time exhausted")
        result = {**reservation, "phase": "prepared", "imports": imported, "inherited_journal": inherited,
                  "preparation_elapsed_seconds": elapsed,
                  "charged_seconds": budget["charged_seconds"] + elapsed,
                  "remaining_seconds": budget["remaining_seconds"] - elapsed}
        settle(result)
        return result
    except Exception as error:
        try:
            elapsed = token.elapsed()
            settle({**reservation, "phase": "preparation_failed",
                    "preparation_elapsed_seconds": elapsed, "error_type": type(error).__name__,
                    "charged_seconds": budget["charged_seconds"] + elapsed,
                    "remaining_seconds": max(0., budget["remaining_seconds"] - elapsed)})
        except Exception as settlement_error:
            error.tpe_preparation_settlement_error = str(settlement_error)[:1000]
        raise
