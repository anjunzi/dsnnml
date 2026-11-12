"""One-shot seeded retry verification claim and cumulative budget settlement."""

import copy
import math
import time

from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_seed_authority import SEED_RETRY_FIELD, capture_seeded_retry_chain
from dsnnml.service.tpe_seed_retry_plan import plan_seeded_retry


def reserve_seeded_retry(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Consume verification once. Never import, train, dispatch or rewrite status.

    A crash or failed settlement leaves the claim consumed. Only the owning
    lifecycle may later persist its disk replica; reservation is not permission
    to execute and cannot be cleared by retrying this method.
    """
    started = time.monotonic()
    authorities = capture_seeded_retry_chain(repository, jobs_root, source_id, child_id,
        cancellation_token=cancellation_token)
    source, child = authorities[-2:]
    if (any(k.startswith("tpe_") for k in child["run"])
            or (source["run"]["attempt"] == 1 and any(k.startswith("tpe_") for k in source["run"]))):
        raise OrderConflictError("seeded retry verification already consumed or unsupported settlement")
    claim = dict(version="seeded-tpe-retry-reservation-v1", phase="verifying",
                 source_run_id=source_id, child_run_id=child_id, recovery_authorized=False)
    claimed = copy.deepcopy(child)
    claimed["run"][SEED_RETRY_FIELD] = claim
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("seeded_retry_before_claim")
        repository._upsert_run(connection, claimed["run"])
    pinned = [*authorities[:-1], claimed]

    def elapsed():
        value = time.monotonic() - started
        if not math.isfinite(value) or value < 0:
            raise ValueError("invalid seeded verification clock")
        return value

    def settle(value):
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, pinned)
            repository._upsert_run(connection, {**claimed["run"], SEED_RETRY_FIELD: value})

    try:
        plan = plan_seeded_retry(repository, jobs_root, source_id, child_id,
            cancellation_token=cancellation_token, _verification_claim=claim)
        observed = elapsed()
        remaining = plan["authority"]["remaining_seconds"] - observed
        if remaining <= 0:
            raise TimeoutError("seeded retry verification exhausted time budget")
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("seeded_retry_before_settlement")
        result = {**claim, "phase": "reserved", "plan": plan,
                  "reserved_epochs": plan["cost"]["planned_reserved_epochs"],
                  "verification_elapsed_seconds": observed,
                  "charged_seconds": plan["authority"]["charged_seconds"] + observed,
                  "remaining_seconds": remaining}
        settle(result)
        return result
    except Exception as error:
        try:
            settle({**claim, "phase": "verification_failed", "verification_elapsed_seconds": elapsed(),
                    "error_type": type(error).__name__})
        except Exception as settlement_error:
            error.seeded_reservation_settlement_error = str(settlement_error)[:1000]
        raise
