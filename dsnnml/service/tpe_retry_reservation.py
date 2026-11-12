"""One-shot internal TPE retry verification and reservation, never dispatch."""

import copy
import math
import os
import time
from pathlib import Path

from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_order_contract import CONTRACT, MULTI_CONTRACT
from dsnnml.service.tpe_retry_plan import plan_multi_tpe_retry, plan_tpe_retry

FIELD = "tpe_recovery_reservation"


def reserve_tpe_retry(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Consume one verification opportunity before numerical/file inspection.

    A crash leaves `verifying`, never an implicit zero-cost retry. Reservations
    pin the plan in existing Run JSON. No schema migration, checkpoint import,
    training or dispatch occurs. The caller must separately persist the disk
    status replica and obtain a future single-use dispatch authorization.
    """
    return _reserve_retry(repository, jobs_root, source_id, child_id,
                          cancellation_token=cancellation_token, multi=False)


def reserve_multi_tpe_retry(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Pin a vector plan and consume verification once; not import/dispatch approval."""
    return _reserve_retry(repository, jobs_root, source_id, child_id,
                          cancellation_token=cancellation_token, multi=True)


def _reserve_retry(repository, jobs_root, source_id, child_id, *, cancellation_token, multi):
    started = time.monotonic()
    contract = MULTI_CONTRACT if multi else CONTRACT
    source = copy.deepcopy(repository.get_run_with_order(source_id))
    child = copy.deepcopy(repository.get_run_with_order(child_id))
    if (isinstance(child, dict) and "tpe_retry_preparation_settlement" in child["run"]
            or os.path.lexists(Path(jobs_root).absolute() / child_id / "tpe-retry-verification-exit.json")):
        raise OrderConflictError("TPE verification already has stopped preparation evidence")
    if (not isinstance(source, dict) or not isinstance(child, dict) or source_id == child_id
            or source["order"] != child["order"]
            or source["run"].get("status") != "failed" or child["run"].get("status") != "running"
            or child["run"].get("source_job_id") != source_id
            or any(record["run"].get("internal_execution_contract") != contract for record in (source, child))):
        raise ValueError("TPE reservation requires a registered direct failed source and running child")
    authorities = capture_delivery_authorities(repository, child, cancellation_token=cancellation_token,
                                                _contract=contract)
    if len(authorities) < 2 or authorities[-2] != source:
        raise ValueError("TPE reservation source differs from complete ancestry")
    claim = {"version": "tpe-multi-retry-reservation-v1" if multi else "tpe-retry-reservation-v1", "phase": "verifying",
             "source_run_id": source_id, "child_run_id": child_id, "recovery_authorized": False}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        if FIELD in child["run"]:
            raise OrderConflictError("TPE retry verification opportunity already consumed")
        claimed = {**child, "run": {**child["run"], FIELD: claim}}
        repository._upsert_run(connection, claimed["run"])
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_before_retry_claim_commit")
    authorities = (*authorities[:-1], claimed)

    def settle(value):
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, authorities)
            repository._upsert_run(connection, {**claimed["run"], FIELD: value})
            if cancellation_token is not None:
                cancellation_token.raise_if_requested("tpe_before_retry_settlement_commit")

    try:
        planner = plan_multi_tpe_retry if multi else plan_tpe_retry
        plan = planner(repository, jobs_root, source_id, child_id, cancellation_token=cancellation_token)
        elapsed = time.monotonic() - started
        if not math.isfinite(elapsed) or elapsed < 0:
            raise ValueError("invalid TPE verification clock")
        authority = plan["authority"]
        remaining = authority["remaining_seconds"] - elapsed
        if remaining <= 0:
            raise TimeoutError("TPE reservation verification exhausted time budget")
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_before_retry_reservation_commit")
        reservation = {**claim, "phase": "reserved", "plan": plan,
                       "verification_elapsed_seconds": elapsed,
                       "charged_seconds": authority["charged_seconds"] + elapsed,
                       "remaining_seconds": remaining,
                       "reserved_epochs": plan["planned_reserved_epochs"]}
        settle(reservation)
        return reservation
    except Exception as error:
        elapsed = time.monotonic() - started
        # If observation/settlement is impossible, preserve the consumed verifying
        # claim rather than invent a successful or zero-cost settlement.
        try:
            if not math.isfinite(elapsed) or elapsed < 0:
                raise ValueError("invalid TPE failed verification clock")
            settle({**claim, "phase": "verification_failed", "verification_elapsed_seconds": elapsed,
                    "error_type": type(error).__name__})
        except Exception as settlement_error:
            error.tpe_reservation_settlement_error = str(settlement_error)[:1000]
        raise
