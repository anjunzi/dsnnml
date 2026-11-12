"""Internal one-shot prepared CPU TPE continuation; not public admission."""

import copy
import hashlib
import os
from dataclasses import replace
from pathlib import Path

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.service.cnn_execution import _parameters, execute_cnn_field
from dsnnml.service.node_runner import NodeRuntimeResources
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_cnn_evidence import candidate_fingerprint, cnn_progress
from dsnnml.service.tpe_cnn_execution import _Deadline, _publish, _with_parameters
from dsnnml.service.tpe_delivery_authority import (
    capture_delivery_authorities,
    check_delivery_authorities,
)
from dsnnml.service.tpe_journal import TPEProposalJournal, _bytes
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)
from dsnnml.service.tpe_retry_plan import plan_multi_tpe_retry, plan_tpe_retry
from dsnnml.service.tpe_retry_preparation import _stable
from dsnnml.service.tpe_retry_reservation import FIELD


def execute_prepared_tpe_retry(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Consume prepared state and continue its exact pending suggestion once.

    The owner must contain this worker and settle real process-exit time. This
    function records cooperative execution time and trial outcomes only; it does
    not publish a model or change the outer Run to succeeded. Failed/canceled
    execution is not reissued; multi-generation admission requires separate work.
    """
    return _execute_retry(repository, jobs_root, source_id, child_id,
                          cancellation_token=cancellation_token, multi=False)


def execute_prepared_multi_tpe_retry(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Continue a pinned vector journal once; owner settlement is still required."""
    return _execute_retry(repository, jobs_root, source_id, child_id,
                          cancellation_token=cancellation_token, multi=True)


def _execute_retry(repository, jobs_root, source_id, child_id, *, cancellation_token, multi):
    compiler = prepare_multi_tpe_order if multi else prepare_tpe_order
    planner = plan_multi_tpe_retry if multi else plan_tpe_retry
    source = copy.deepcopy(repository.get_run_with_order(source_id))
    child = copy.deepcopy(repository.get_run_with_order(child_id))
    ready = child["run"].get(FIELD) if isinstance(child, dict) else None
    if (not isinstance(ready, dict) or ready.get("phase") != "prepared"
            or ready.get("source_run_id") != source_id or ready.get("child_run_id") != child_id
            or "tpe_supervised_settlement" in child["run"]
            or child["run"].get("status") != "running" or not isinstance(source, dict)
            or source["run"].get("status") != "failed"):
        raise OrderConflictError("TPE execution requires its unused prepared direct retry")
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_retry_preparation_supervision import (
        _execution_prepared_snapshot,
        load_multi_retry_execution_prepared,
        load_retry_execution_prepared,
    )
    budget_loader = load_multi_retry_execution_prepared if multi else load_retry_execution_prepared

    workspace = Path(jobs_root).absolute() / child_id
    if os.path.lexists(workspace / "tpe-retry-supervised-exit.json"):
        raise OrderConflictError("training execution already has stopped owner evidence")
    original_ready = ready
    ready = _execution_prepared_snapshot(workspace, child["run"], original_ready)
    if multi and ready is original_ready:
        raise OrderConflictError("vector execution requires its owned import seal")
    if ready["remaining_seconds"] <= 0:
        raise OrderConflictError("training execution has no remaining supervised budget")
    token = _Deadline(ready["remaining_seconds"], cancellation_token)
    token.raise_if_requested("tpe_before_execution_claim")
    authorities = capture_delivery_authorities(repository, child, cancellation_token=token,
                                                _contract=MULTI_CONTRACT if multi else CONTRACT)
    if len(authorities) < 2 or authorities[-2] != source:
        raise ValueError("training execution source authority changed")
    if ready is not original_ready:
        context = compiler(child["order"], workspace, child_id)["context"]
        request = NodeExecutionRequest(f"{child_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
        if budget_loader(repository, request, child["order"], cancellation_token=token) != ready:
            raise ValueError("training execution budget changed before claim")
    token.raise_if_requested("tpe_before_execution_commit")
    claim = {**ready, "phase": "executing"}
    claimed = {**child, "run": {**child["run"], FIELD: claim}}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        repository._upsert_run(connection, claimed["run"])
    authorities = (*authorities[:-1], claimed)
    root = Path(jobs_root).absolute() / child_id / "tpe"
    identity = ready["plan"]["authority"]["identity"]
    journal = TPEProposalJournal(root / "journal", identity)
    extra_epochs = ready["reserved_epochs"] - ready["inherited_journal"]["historical_reserved_epochs"]

    def check():
        token.raise_if_requested("tpe_retry_execution_authority")
        check_delivery_authorities(repository, authorities, cancellation_token=token)

    def finish(phase, error=None):
        snapshot = journal.read()
        if phase == "trials_completed":
            check()
        elapsed = token.elapsed()
        if phase == "trials_completed" and elapsed >= token.seconds:
            raise TimeoutError("TPE execution exceeded remaining time")
        terminal = {"version": "tpe-retry-terminal-v1", "identity": identity,
                    "source_run_id": source_id, "child_run_id": child_id, "phase": phase,
                    "execution_elapsed_seconds": elapsed, "charged_seconds": ready["charged_seconds"] + elapsed,
                    "remaining_seconds": max(0., ready["remaining_seconds"] - elapsed),
                    "reserved_epochs": snapshot["state"]["epoch_budget"]["reserved"] + extra_epochs,
                    "replay_reserved_epochs": extra_epochs, "journal_sha256": snapshot["sha256"],
                    "journal_revision": snapshot["state"]["revision"],
                    "error_type": type(error).__name__ if error else None, "recovery_authorized": False}
        _publish(root / "retry-terminal.json", terminal)
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, authorities)
            repository._upsert_run(connection, {**claimed["run"], FIELD: {**ready, **terminal}})
        return terminal

    try:
        check()
        plan = planner(repository, jobs_root, source_id, child_id, cancellation_token=token)
        if _stable(plan) != _stable(ready["plan"]):
            raise ValueError("TPE source changed after preparation")
        snapshot = journal.read()
        if snapshot["sha256"] != ready["inherited_journal"]["sha256"] or extra_epochs < 0:
            raise ValueError("TPE prepared journal or replay budget changed")
        prepared = compiler(child["order"], root.parent, child_id)
        base = replace(prepared["context"], cancellation_token=token)

        def context_for(event, parameters):
            fingerprint = candidate_fingerprint(identity, event, parameters)
            trial = _with_parameters(base, parameters)
            return replace(trial, execution_fingerprint=fingerprint,
                envelope=replace(trial.envelope, execution_fingerprint=fingerprint),
                runtime=NodeRuntimeResources.from_local_workspace(child_id, root / f"trial-{event['number'] + 1:03d}",
                    device="cpu", metadata={"defer_cnn_checkpoint_cleanup": True}))

        imported = {item["number"]: item for item in plan["candidates"]}
        for number, item in imported.items():
            event = {**snapshot["state"]["history"][number], "kind": "pending", "value": None}
            actual = cnn_progress(identity, event, context_for(event, item["candidate"]["parameters"]), root,
                                  expected=item["checkpoint"])
            if actual["progress"] != item["progress"]:
                raise ValueError("TPE imported numerical progress changed")
        check()
        _publish(root / "retry-start.json", {"version": "tpe-retry-start-v1", "identity": identity,
            "source_run_id": source_id, "child_run_id": child_id,
            "prepared_sha256": hashlib.sha256(_bytes(ready)).hexdigest(),
            "prior_charged_seconds": ready["charged_seconds"], "reserved_epochs": ready["reserved_epochs"]})
        revision = snapshot["state"]["revision"]
        while True:
            check()
            proposal = journal.propose(revision, cancellation_token=token)
            revision = proposal["revision"]
            if proposal["status"] == "complete":
                break
            if proposal["status"] not in {"append_event", "resume_pending"}:
                raise ValueError("TPE retry cannot continue exhausted or failed suggestions")
            event = proposal["event"]
            if event["kind"] == "duplicate":
                continue
            item = imported.pop(event["number"], None)
            if item is not None:
                trial = context_for(event, item["candidate"]["parameters"])
                progress = item["progress"]
                check()
                execute_cnn_field(trial, _selection_only=True,
                                  _required_progress=(progress["completed_epoch"], progress["completed_batches"]))
            else:
                parameters = _parameters(_with_parameters(base, {**base.parameters, **event["params"]}))
                current = journal.read()["state"]["epoch_budget"]
                if current["reserved"] + extra_epochs + parameters["epochs"] > current["limit"]:
                    raise TimeoutError("TPE retry cumulative epoch budget exhausted")
                (root / f"trial-{event['number'] + 1:03d}").mkdir(exist_ok=False)
                trial = context_for(event, parameters)
                revision = journal.reserve_cnn(revision, trial)["revision"]
                check()
                execute_cnn_field(trial, _selection_only=True)
            check()
            revision = journal.complete_cnn(revision, trial)["revision"]
        terminal = finish("trials_completed")
        return {"terminal": terminal, "journal": journal.read(), "delivery_performed": False}
    except Exception as error:
        try:
            finish("canceled" if isinstance(error, CancellationRequested) else "failed", error)
        except Exception as settlement_error:
            error.tpe_retry_settlement_error = str(settlement_error)[:1000]
        raise
