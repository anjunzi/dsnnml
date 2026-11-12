"""Single-use seeded import preparation; never a training dispatch grant."""

import copy
import math
from pathlib import Path

from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_cnn_execution import _Deadline, _publish
from dsnnml.service.tpe_order_contract import prepare_seeded_tpe_order
from dsnnml.service.tpe_seed_authority import SEED_RETRY_FIELD, capture_seeded_retry_chain
from dsnnml.service.tpe_seed_import import import_seeded_search
from dsnnml.service.tpe_seed_retry_plan import plan_seeded_retry


def _stable(plan):
    return {k: v for k, v in plan.items()
            if k not in {"verification_elapsed_seconds", "remaining_seconds_after_verification"}}


def prepare_seeded_retry(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Consume a reserved preparation, revalidate source, import, settle time.

    Failures retain preparation_failed (or preparing if authority changed).
    Existing/partial targets are never deleted or reused by a second call.
    """
    records = capture_seeded_retry_chain(repository, jobs_root, source_id, child_id,
        cancellation_token=cancellation_token)
    source, child = records[-2:]
    reservation = child["run"].get(SEED_RETRY_FIELD)
    if (not isinstance(reservation, dict) or reservation.get("phase") != "reserved"
            or reservation.get("source_run_id") != source_id or reservation.get("child_run_id") != child_id
            or reservation.get("recovery_authorized") is not False):
        raise OrderConflictError("seeded preparation requires unused reserved retry")
    plan = reservation.get("plan")
    if not isinstance(plan, dict) or not isinstance(plan.get("cost"), dict) or not isinstance(plan.get("authority"), dict):
        raise ValueError("missing seeded reserved numerical plan")
    for name in ("verification_elapsed_seconds", "charged_seconds", "remaining_seconds"):
        v = reservation.get(name)
        if type(v) not in (int, float) or not math.isfinite(v) or v < 0:
            raise ValueError("invalid seeded reserved time")
    limit = source["order"]["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"]
    if (reservation["remaining_seconds"] <= 0
            or type(reservation.get("reserved_epochs")) is not int
            or reservation["reserved_epochs"] != plan["cost"].get("planned_reserved_epochs")
            or not math.isclose(reservation["charged_seconds"] + reservation["remaining_seconds"], limit, abs_tol=1e-9)
            or not math.isclose(reservation["charged_seconds"], plan["authority"]["charged_seconds"]
                                + reservation["verification_elapsed_seconds"], abs_tol=1e-9)):
        raise ValueError("seeded reserved budget differs from numerical plan")
    token = _Deadline(reservation["remaining_seconds"], cancellation_token)
    claim = {**copy.deepcopy(reservation), "phase": "preparing"}
    claimed = {**child, "run": {**child["run"], SEED_RETRY_FIELD: claim}}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, records)
        token.raise_if_requested("seeded_before_preparation_claim")
        repository._upsert_run(connection, claimed["run"])

    def settle(value):
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, [*records[:-1], claimed])
            # Immutable disk intent precedes DB commit. An orphaned receipt is
            # ambiguous, never silently overwritten by a second settlement.
            _publish(Path(jobs_root).absolute() / child_id / "seeded-tpe-preparation-terminal.json",
                     dict(version="seeded-tpe-preparation-terminal-v1",
                          authorities=[*records[:-1], claimed], terminal=value,
                          recovery_authorized=False))
            repository._upsert_run(connection, {**claimed["run"], SEED_RETRY_FIELD: value})

    try:
        fresh = plan_seeded_retry(repository, jobs_root, source_id, child_id,
            cancellation_token=token, _verification_claim=claim)
        if _stable(fresh) != _stable(plan):
            raise ValueError("seeded source differs from reserved plan")
        root = Path(jobs_root).absolute()
        numerical_source = plan["authority"]["stopped"].get("numerical_source_run_id", source_id)
        contexts = [prepare_seeded_tpe_order(record["order"], root / run_id, run_id)
                    for record, run_id in ((source, numerical_source), (child, child_id))]
        for compiled in contexts:
            compiled["context"].cancellation_token = token
        imported = import_seeded_search(*contexts, expected_cost=plan["cost"], cancellation_token=token,
            inherited_replay_reserved_epochs=plan["authority"]["stopped"].get("inherited_replay_reserved_epochs", 0))
        if _stable(plan_seeded_retry(repository, jobs_root, source_id, child_id,
                cancellation_token=token, _verification_claim=claim)) != _stable(plan):
            raise ValueError("seeded source changed during preparation")
        token.raise_if_requested("seeded_before_preparation_settlement")
        elapsed = token.elapsed()
        if elapsed >= token.seconds:
            raise TimeoutError("seeded preparation time exhausted")
        result = {**reservation, "phase": "prepared", "import": imported,
                  "preparation_elapsed_seconds": elapsed,
                  "charged_seconds": reservation["charged_seconds"] + elapsed,
                  "remaining_seconds": reservation["remaining_seconds"] - elapsed}
        settle(result)
        return result
    except Exception as error:
        try:
            elapsed = token.elapsed()
            settle({**reservation, "phase": "preparation_failed", "error_type": type(error).__name__,
                    "preparation_elapsed_seconds": elapsed,
                    "charged_seconds": reservation["charged_seconds"] + elapsed,
                    "remaining_seconds": max(0., reservation["remaining_seconds"] - elapsed)})
        except Exception as settlement_error:
            error.seeded_preparation_settlement_error = str(settlement_error)[:1000]
        raise
