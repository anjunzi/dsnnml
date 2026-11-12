"""Single-use internal seeded retry training; not public delivery or supervision."""

import copy
import math
from pathlib import Path

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_authority import SEED_RETRY_FIELD, capture_seeded_retry_chain
from dsnnml.service.tpe_seed_preparation import _stable
from dsnnml.service.tpe_seed_replay_cost import inspect_seed_replay_cost
from dsnnml.service.tpe_seed_retry_plan import (
    open_seeded_search,
    plan_seeded_retry,
    seeded_candidate_context,
)


def execute_seeded_retry(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Consume prepared exactly once and train serially under cumulative budget.

    Must be invoked by an owning trusted worker. This function does not supply
    process containment or convert the Run to succeeded: selection/export and
    terminal supervision remain separate. A failed/canceled claim is consumed.
    """
    records = capture_seeded_retry_chain(repository, jobs_root, source_id, child_id,
        cancellation_token=cancellation_token)
    source, child = records[-2:]
    prepared = child["run"].get(SEED_RETRY_FIELD)
    if (not isinstance(prepared, dict) or prepared.get("phase") != "prepared"
            or prepared.get("source_run_id") != source_id or prepared.get("child_run_id") != child_id
            or prepared.get("recovery_authorized") is not False):
        raise OrderConflictError("seeded execution requires unused prepared retry")
    for key in ("remaining_seconds", "charged_seconds", "verification_elapsed_seconds", "preparation_elapsed_seconds"):
        v = prepared.get(key)
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError("invalid seeded execution time budget")
    plan = prepared["plan"]
    limit = source["order"]["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"]
    if (prepared["remaining_seconds"] <= 0 or type(prepared["reserved_epochs"]) is not int
            or prepared["reserved_epochs"] != plan["cost"]["planned_reserved_epochs"]
            or not math.isclose(prepared["charged_seconds"] + prepared["remaining_seconds"], limit, abs_tol=1e-9)
            or not math.isclose(prepared["charged_seconds"], plan["authority"]["charged_seconds"]
                + prepared["verification_elapsed_seconds"] + prepared["preparation_elapsed_seconds"], abs_tol=1e-9)):
        raise ValueError("seeded execution budget differs from prepared plan")
    token = _Deadline(prepared["remaining_seconds"], cancellation_token)
    claim = {**copy.deepcopy(prepared), "phase": "executing"}
    claimed = {**child, "run": {**child["run"], SEED_RETRY_FIELD: claim}}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, records)
        token.raise_if_requested("seeded_before_execution_claim")
        repository._upsert_run(connection, claimed["run"])
    search = None
    extra = plan["cost"]["replay_reserved_epochs"]

    def settle(phase, error=None):
        snapshot = search.read() if search is not None else None
        reserved = snapshot["reserved_epochs"] + extra if snapshot else prepared["reserved_epochs"]
        elapsed = token.elapsed()
        result = {**prepared, "phase": phase, "execution_elapsed_seconds": elapsed,
                  "charged_seconds": prepared["charged_seconds"] + elapsed,
                  "remaining_seconds": max(0., prepared["remaining_seconds"] - elapsed),
                  "reserved_epochs": reserved, "journal": snapshot, "delivery_performed": False,
                  "error_type": type(error).__name__ if error else None}
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, [*records[:-1], claimed])
            if error is None:
                token.raise_if_requested("seeded_before_execution_settlement")
            repository._upsert_run(connection, {**claimed["run"], SEED_RETRY_FIELD: result})
        return result

    try:
        fresh = plan_seeded_retry(repository, jobs_root, source_id, child_id,
            cancellation_token=token, _verification_claim=claim)
        if _stable(fresh) != _stable(plan):
            raise ValueError("seeded source differs from prepared plan")
        compiled = prepare_seeded_tpe_order(child["order"], Path(jobs_root) / child_id, child_id)
        compiled["context"].cancellation_token = token
        search = open_seeded_search(compiled)
        def context(journal, seed):
            return seeded_candidate_context(compiled, journal, seed)
        if inspect_seed_replay_cost(search, context, cancellation_token=token,
                inherited_replay_reserved_epochs=plan["authority"]["stopped"].get(
                    "inherited_replay_reserved_epochs", 0)) != plan["cost"]:
            raise ValueError("seeded imported target differs from prepared plan")
        imported = {(item["number"], item["seed"]): item for item in plan["cost"]["seeds"]}
        while True:
            token.raise_if_requested("seeded_retry_loop")
            snapshot = search.verify(context)
            decision = snapshot["decision"]["status"]
            if decision == "complete":
                break
            if decision == "append_event":
                search.advance(snapshot["state"]["revision"], context, cancellation_token=token)
                continue
            if decision != "resume_pending":
                raise RuntimeError("seeded search stopped: " + decision)
            journal = search.candidate(context)
            seed_state = journal.read()
            if seed_state["plan"]["status"] == "completed":
                search.advance(snapshot["state"]["revision"], context, cancellation_token=token)
                continue
            seed = seed_state["plan"]["next_seed"]
            event = journal.contract["history"][-1]
            reserved = len(seed_state["state"]["reservations"]) > len(seed_state["state"]["observations"])
            progress = None
            if reserved:
                item = imported.pop((event["number"], seed), None)
                if item is None:
                    raise ValueError("seed reservation lacks single-use imported progress")
                progress = (item["progress"]["completed_epoch"], item["progress"]["completed_batches"])
            else:
                if snapshot["reserved_epochs"] + extra + compiled["parameters"]["epochs"] > compiled["max_reserved_epochs"]:
                    raise TimeoutError("seeded retry cumulative epoch budget exhausted")
                workspace = journal._storage.directory.parent / f"seed-{seed:010d}" / f"trial-{event['number'] + 1:03d}"
                workspace.mkdir(parents=True, exist_ok=False)
                journal.advance(seed_state["state"]["revision"], lambda s: context(journal, s))
            token.raise_if_requested("seeded_retry_before_training")
            execute_cnn_field(context(journal, seed), _selection_only=True, _required_progress=progress)
            journal.advance(journal.read()["state"]["revision"], lambda s: context(journal, s), complete=True)
        if _stable(plan_seeded_retry(repository, jobs_root, source_id, child_id,
                cancellation_token=token, _verification_claim=claim)) != _stable(plan):
            raise ValueError("seeded source changed during execution")
        token.raise_if_requested("seeded_retry_complete")
        return settle("trials_completed")
    except Exception as error:
        try:
            settle("execution_canceled" if isinstance(error, CancellationRequested) else "execution_failed", error)
        except Exception as settlement_error:
            error.seeded_execution_settlement_error = str(settlement_error)[:1000]
        raise
