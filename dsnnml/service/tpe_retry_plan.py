"""Numerical, stopped-source retry planning; no reservation or dispatch grant."""

from dataclasses import replace
from pathlib import Path

from dsnnml.service.cnn_search_evidence import checkpoint_snapshot
from dsnnml.service.node_runner import NodeRuntimeResources
from dsnnml.service.tpe_cnn_evidence import cnn_progress, completion_observation, validate_receipt
from dsnnml.service.tpe_cnn_execution import _Deadline, _with_parameters
from dsnnml.service.tpe_delivery_audit import reuse_delivery_evidence, reuse_multi_training_plan
from dsnnml.service.tpe_journal import TPEProposalJournal
from dsnnml.service.tpe_order_contract import (
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)
from dsnnml.service.tpe_supervision import (
    inspect_stopped_multi_tpe_retry,
    inspect_stopped_tpe_retry,
)


def plan_tpe_retry(repository, jobs_root, source_id, child_id, *, cancellation_token=None, _historical=False):
    """Bind stopped authority, all reserved candidates and conservative replay cost.

    The returned plan is ephemeral evidence, not a reusable budget token. A
    future admission transaction must pin it and charge verification/dispatch
    elapsed time; no failed reservation is refunded here. Missing checkpoints
    are rejected, never inferred as zero work or permission to restart.
    """
    if type(_historical) is not bool:
        raise ValueError("historical retry planning mode must be boolean")
    return _plan_tpe_retry(repository, jobs_root, source_id, child_id,
                           cancellation_token=cancellation_token, _historical=_historical)


@reuse_delivery_evidence
def _plan_tpe_retry(repository, jobs_root, source_id, child_id, *, cancellation_token=None, _historical=False):
    """Reuse nested read-only proofs only under full lineage/byte/identity guards."""
    return _plan_retry(repository, jobs_root, source_id, child_id,
        cancellation_token=cancellation_token, historical=_historical, multi=False)


@reuse_multi_training_plan
def plan_multi_tpe_retry(repository, jobs_root, source_id, child_id, *, cancellation_token=None, _historical=False):
    """Internal vector candidate evidence and replay cost, never a reservation."""
    if type(_historical) is not bool:
        raise ValueError("historical retry planning mode must be boolean")
    return _plan_retry(repository, jobs_root, source_id, child_id,
        cancellation_token=cancellation_token, historical=_historical, multi=True)


def _validate_completed_progress(identity, spec, event, receipt, progress, *, multi):
    if (receipt is None or progress["completed_epoch"] != progress["total_epochs"]
            or progress["best_epoch"] != receipt["record"]["best_epoch"]):
        raise ValueError("TPE completed observation differs from numerical checkpoint")
    if multi:
        validate_receipt(identity, event, receipt, spec=spec)
        actual = {**receipt["record"], "best_val_loss": progress["best_val_loss"],
                  "trainable_parameter_count": progress["trainable_parameter_count"]}
        observed = completion_observation(spec, actual)
    else:
        observed = progress["best_val_loss"]
    if observed != event["value"]:
        raise ValueError("TPE completed observation differs from numerical checkpoint")


def _plan_retry(repository, jobs_root, source_id, child_id, *, cancellation_token, historical, multi):
    token = _Deadline(3600, cancellation_token)

    def inspect_authority():
        if multi:
            return inspect_stopped_multi_tpe_retry(repository, jobs_root, source_id, child_id,
                                                   cancellation_token=token, _historical=historical)
        return inspect_stopped_tpe_retry(repository, jobs_root, source_id, child_id,
                                         cancellation_token=token, _historical=historical)

    authority = inspect_authority()
    token.seconds = authority["remaining_seconds"]
    token.raise_if_requested("tpe_retry_plan_time")
    record = repository.get_run_with_order(source_id)
    numeric_id = authority.get("checkpoint_source_run_id", source_id)
    if numeric_id != source_id:
        from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities

        ancestry = (capture_delivery_authorities(repository, record, cancellation_token=token, _contract=MULTI_CONTRACT)
                    if multi else capture_delivery_authorities(repository, record, cancellation_token=token))
        if numeric_id not in {item["run"]["job_id"] for item in ancestry[:-1]}:
            raise ValueError("TPE numerical source is outside the failed ancestry")
    numeric_record = repository.get_run_with_order(numeric_id)
    root = Path(jobs_root).absolute() / numeric_id
    prepared = (prepare_multi_tpe_order if multi else prepare_tpe_order)(record["order"], root, numeric_id)
    base = prepared["context"]
    journal = TPEProposalJournal(root / "tpe/journal", authority["identity"])
    snapshot = journal.read()
    if snapshot["sha256"] != authority["journal_sha256"]:
        raise ValueError("TPE retry plan journal differs from stopped evidence")
    state = snapshot["state"]
    receipts = {item["record"]["trial"]: item for item in state["receipts"]}
    candidates, replay_epochs = [], 0
    for reservation in state["epoch_budget"]["reservations"]:
        token.raise_if_requested("tpe_retry_plan_candidate")
        event = state["history"][reservation["number"]]
        number = event["number"] + 1
        trial = _with_parameters(base, reservation["parameters"])
        trial = replace(trial, cancellation_token=token, execution_fingerprint=reservation["fingerprint"],
                        envelope=replace(trial.envelope, execution_fingerprint=reservation["fingerprint"]),
                        runtime=NodeRuntimeResources.from_local_workspace(numeric_id, root / f"tpe/trial-{number:03d}",
                            device="cpu", metadata={"defer_cnn_checkpoint_cleanup": True}))
        receipt = receipts.get(number)
        evidence = cnn_progress(authority["identity"], {**event, "kind": "pending", "value": None},
                                trial, root / "tpe", expected=receipt["checkpoint"] if receipt else None)
        progress = evidence["progress"]
        if event["kind"] == "completed":
            _validate_completed_progress(authority["identity"], prepared.get("spec"), event, receipt, progress, multi=multi)
        # A partial batch does not refund any fraction of its containing epoch.
        cost = progress["total_epochs"] - progress["completed_epoch"]
        replay_epochs += cost
        candidates.append({"number": event["number"], "kind": event["kind"],
                           **evidence, "additional_reserved_epochs": cost})
    reserved = authority["reserved_epochs"] + replay_epochs
    if reserved > prepared["max_reserved_epochs"]:
        raise TimeoutError("TPE retry replay exceeds cumulative epoch budget")
    if (journal.read() != snapshot or repository.get_run_with_order(source_id) != record
            or repository.get_run_with_order(numeric_id) != numeric_record
            or inspect_authority() != authority):
        raise ValueError("TPE retry source changed during numerical planning")
    for candidate in candidates:
        checkpoint_snapshot(root / "tpe", candidate["number"] + 1, base.component, base.node_id,
                            candidate["progress"]["total_epochs"], expected=candidate["checkpoint"],
                            cancellation_token=token, require_completed=False)
    token.raise_if_requested("tpe_retry_plan_complete")
    elapsed = token.elapsed()
    if elapsed >= token.seconds:
        raise TimeoutError("TPE retry verification exhausted remaining time")
    return {"version": "tpe-multi-retry-plan-v1" if multi else "tpe-retry-plan-v1", "authority": authority, "candidates": candidates,
            "prior_reserved_epochs": authority["reserved_epochs"], "replay_reserved_epochs": replay_epochs,
            "planned_reserved_epochs": reserved, "remaining_epochs_after_reservation": prepared["max_reserved_epochs"] - reserved,
            "verification_elapsed_seconds": elapsed,
            "remaining_seconds_after_verification": token.seconds - elapsed,
            "recovery_authorized": False, "reservation_performed": False}
