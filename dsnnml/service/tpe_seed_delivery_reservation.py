"""One-shot delivery selection reservation against a supervised seeded retry."""

import copy
from pathlib import Path

from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_attempt_evidence import _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT, prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_authority import SEED_RETRY_FIELD, capture_seeded_retry_chain
from dsnnml.service.tpe_seed_delivery_source import (
    RECOVERY_FIELD,
    delivery_source_bill,
    inspect_delivery_source,
)
from dsnnml.service.tpe_seed_selection import inspect_seeded_selection
from dsnnml.service.tpe_seed_settlement import DELIVERY_FIELD, SETTLEMENT_FIELD


def reserve_seeded_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Consume verification once; reserve fixed-seed evidence without exporting.

    All failed ancestors are pinned for supervised training retries. Failed
    verification is consumed with elapsed time; authority changes leave verifying
    rather than overwrite another owner. This is not fresh-root admission.
    """
    token = _Deadline(3600, cancellation_token)
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    if not isinstance(before, dict):
        raise ValueError("seeded delivery Run is missing")
    if DELIVERY_FIELD in before["run"]:
        raise OrderConflictError("seeded delivery opportunity already consumed")
    bill = delivery_source_bill(before["run"])
    inherited = RECOVERY_FIELD in before["run"]
    if (not isinstance(bill, dict) or bill.get("phase") != ("delivery_ready" if inherited else "trials_completed")
            or (not inherited and bill.get("settlement_performed") is not True) or bill.get("recovery_authorized") is not False
            or not _seconds(bill.get("charged_seconds")) or not _seconds(bill.get("remaining_seconds"))
            or not 0 < bill["remaining_seconds"] <= 3600):
        raise ValueError("seeded delivery requires completed supervised training with remaining budget")
    token.seconds = bill["remaining_seconds"]
    root = Path(jobs_root).absolute() / run_id
    records = capture_seeded_retry_chain(repository, root.parent, before["run"]["source_job_id"], run_id,
                                    cancellation_token=token, _contract=SEEDED_CONTRACT)
    if (records[-1] != before
            or {k for k in before["run"] if k.startswith("tpe_")} != (
                {RECOVERY_FIELD} if inherited else {SEED_RETRY_FIELD, SETTLEMENT_FIELD})):
        raise ValueError("seeded delivery requires unchanged first retry authority")
    claim = dict(version="seeded-tpe-delivery-reservation-v1", phase="verifying",
                 run_id=run_id, delivery_authorized=False)
    claimed = {**before, "run": {**before["run"], DELIVERY_FIELD: claim}}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, records)
        token.raise_if_requested("seeded_before_delivery_claim")
        repository._upsert_run(connection, claimed["run"])
        token.raise_if_requested("seeded_delivery_claim_commit")
    authorities = [*records[:-1], claimed]

    def settle(value, *, success=False):
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, authorities)
            repository._upsert_run(connection, {**claimed["run"], DELIVERY_FIELD: value})
            if success:
                token.raise_if_requested("seeded_delivery_reservation_commit")

    try:
        compiled = prepare_seeded_tpe_order(before["order"], root, run_id)
        context = compiled["context"]
        request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
        def source():
            return inspect_delivery_source(repository, request, before["order"],
                                        cancellation_token=token, _delivery_claim=claim)
        if source() != bill:
            raise ValueError("seeded delivery source differs from supervised settlement")
        token.raise_if_requested("seeded_delivery_selection")
        selected = inspect_seeded_selection(compiled, expected_journal_sha256=bill["journal_sha256"],
            timeout_seconds=token.seconds - token.elapsed(), cancellation_token=token)
        if source() != bill:
            raise ValueError("seeded delivery source changed during selection")
        token.raise_if_requested("seeded_delivery_verified")
        elapsed = token.elapsed()
        result = {**claim, "phase": "reserved", "source": bill, "selection": selected,
                  "verification_elapsed_seconds": elapsed,
                  "charged_seconds": bill["charged_seconds"] + elapsed,
                  "remaining_seconds": max(0., bill["remaining_seconds"] - elapsed),
                  "reserved_epochs": bill["reserved_epochs"]}
        settle(result, success=True)
        return result
    except Exception as error:
        elapsed = token.elapsed()
        try:
            settle({**claim, "phase": "verification_failed", "source": bill,
                    "verification_elapsed_seconds": elapsed, "error_type": type(error).__name__,
                    "charged_seconds": bill["charged_seconds"] + elapsed,
                    "remaining_seconds": max(0., bill["remaining_seconds"] - elapsed),
                    "reserved_epochs": bill["reserved_epochs"]})
        except Exception as settlement_error:
            error.seeded_delivery_settlement_error = str(settlement_error)[:1000]
        raise
