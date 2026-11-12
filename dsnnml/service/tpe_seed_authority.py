"""Read-only seeded lineage/stop proof with cumulative closed-child evidence."""

from pathlib import Path

from dsnnml.service.node_runner import NodeExecutionRequest
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT, prepare_seeded_tpe_order
from dsnnml.service.tpe_retry_authority import _inspect_retry_lineage
from dsnnml.service.tpe_supervision import inspect_seeded_tpe_stopped

SEED_RETRY_FIELD = "tpe_seed_recovery_reservation"


def require_seeded_training_ancestors(authorities, *, include_current=False, allow_preparation=False, allow_delivery=False):
    """Structural scope only; numerical proof remains mandatory before execution."""
    if len(authorities) < (1 if include_current else 2):
        raise ValueError("seeded recovery requires a child with training ancestry")
    for index, item in enumerate(authorities if include_current else authorities[:-1]):
        run = item["run"]
        keys = {k for k in run if k.startswith("tpe_")}
        if allow_delivery and index == 0 and run.get("status") == "failed":
            root_delivery = {"tpe_seed_root_delivery", "tpe_seed_root_export_settlement"}
            root_publication = {"tpe_seed_root_publication", "tpe_seed_root_publication_settlement"}
            if keys in (root_delivery, root_delivery | root_publication):
                field = ("tpe_seed_root_publication_settlement" if root_publication <= keys
                         else "tpe_seed_root_export_settlement")
                if isinstance(run.get(field), dict) and run[field].get("phase") == "failed":
                    continue  # Structural scope only; owning source proof is mandatory.
        if allow_delivery and index and run.get("status") == "failed":
            if (keys == {"tpe_seed_delivery_recovery"} and isinstance(run["tpe_seed_delivery_recovery"], dict)
                    and run["tpe_seed_delivery_recovery"].get("phase") == "import_failed"):
                continue
            delivery = {"tpe_seed_delivery_reservation", "tpe_seed_export_settlement"}
            training = {SEED_RETRY_FIELD, "tpe_seed_supervised_settlement"}
            inherited = {"tpe_seed_delivery_recovery"}
            published = {"tpe_seed_publication", "tpe_seed_publication_settlement"}
            if keys in (training | delivery, inherited | delivery, training | delivery | published, inherited | delivery | published):
                field = "tpe_seed_publication_settlement" if published <= keys else "tpe_seed_export_settlement"
                if isinstance(run.get(field), dict) and run[field].get("phase") == "failed":
                    continue
        if (allow_preparation and index and run.get("status") == "failed" and keys == {SEED_RETRY_FIELD}
                and isinstance(run[SEED_RETRY_FIELD], dict)
                and run[SEED_RETRY_FIELD].get("phase") == "preparation_failed"):
            continue
        expected = set() if index == 0 else {SEED_RETRY_FIELD, "tpe_seed_supervised_settlement"}
        if run.get("status") != "failed" or keys != expected:
            raise ValueError("seeded recovery requires failed training-only ancestors")
        if index:
            bill = run["tpe_seed_supervised_settlement"]
            if not isinstance(bill, dict) or bill.get("phase") not in {
                    "execution_failed", "preclaim_stopped", "execution_interrupted"}:
                raise ValueError("seeded recovery ancestor has unsupported training outcome")


def capture_seeded_retry_chain(repository, jobs_root, source_id, child_id, *, _contract=SEEDED_CONTRACT, **kwargs):
    """Validate direct disk replicas and pin every ancestor for CAS."""
    if _contract != SEEDED_CONTRACT:
        raise ValueError("seeded ancestry requires its own execution contract")
    pair = _inspect_retry_lineage(repository, jobs_root, source_id, child_id,
                                  _contract=SEEDED_CONTRACT, **kwargs)
    chain = capture_delivery_authorities(repository, pair[-1], _contract=SEEDED_CONTRACT,
                                         cancellation_token=kwargs.get("cancellation_token"))
    if list(chain[-2:]) != pair:
        raise ValueError("seeded direct lineage changed during ancestry capture")
    return list(chain)


def inspect_seeded_source_stop(repository, jobs_root, source_id, *, cancellation_token=None):
    """Choose actual root/training/preparation evidence, never a caller's stage."""
    before = repository.get_run_with_order(source_id)
    run = before["run"]
    if run["attempt"] == 1:
        compiled = prepare_seeded_tpe_order(before["order"], Path(jobs_root) / source_id, source_id)
        context = compiled["context"]
        request = NodeExecutionRequest(f"{source_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
        return inspect_seeded_tpe_stopped(request, before["order"])
    reservation = run.get(SEED_RETRY_FIELD)
    if isinstance(reservation, dict) and reservation.get("phase") == "preparation_failed":
        from dsnnml.service.tpe_seed_preparation_failure import inspect_seeded_preparation_failure
        return inspect_seeded_preparation_failure(repository, jobs_root, source_id,
                                                  cancellation_token=cancellation_token, _closed=True)
    from dsnnml.service.tpe_seed_retry_failure import inspect_closed_seeded_training_source
    return inspect_closed_seeded_training_source(repository, jobs_root, source_id,
                                                 cancellation_token=cancellation_token)


def inspect_seeded_retry_source(repository, jobs_root, source_id, child_id, *, cancellation_token=None,
                                _verification_claim=None, _closed_status=None):
    """Bind a direct child to root stop or recursively re-proven closed training.

    Delivery-consuming sources still require a separate recovery contract.
    """
    root = Path(jobs_root).absolute()
    if _closed_status is not None and (_closed_status != "failed" or not isinstance(_verification_claim, dict)
                                      or _verification_claim.get("phase") != "preparing"):
        raise ValueError("closed source planning requires a failed preparation inspection")
    expected = dict(version="seeded-tpe-retry-reservation-v1", phase="verifying",
                    source_run_id=source_id, child_run_id=child_id, recovery_authorized=False)
    if _verification_claim is not None:
        if not isinstance(_verification_claim, dict):
            raise ValueError("invalid seeded verification claim")
        if _verification_claim.get("phase") in {"preparing", "executing"}:
            fields = set(expected) | {"plan", "reserved_epochs", "verification_elapsed_seconds",
                                      "charged_seconds", "remaining_seconds"}
            if _verification_claim["phase"] == "executing":
                fields |= {"import", "preparation_elapsed_seconds"}
            if (set(_verification_claim) != fields or any(_verification_claim.get(k) != v
                    for k, v in expected.items() if k != "phase")
                    or _verification_claim.get("recovery_authorized") is not False):
                raise ValueError("invalid seeded preparation claim")
            expected = _verification_claim
        elif _verification_claim != expected:
            raise ValueError("invalid seeded verification claim")

    def observe():
        records = _inspect_retry_lineage(repository, root, source_id, child_id,
            cancellation_token=cancellation_token, _contract=SEEDED_CONTRACT, _closed_status=_closed_status)
        source_keys = {key for key in records[0]["run"] if key.startswith("tpe_")}
        child_keys = {key for key in records[1]["run"] if key.startswith("tpe_")}
        allowed = {SEED_RETRY_FIELD} if _verification_claim is not None else set()
        source_allowed = set() if records[0]["run"]["attempt"] == 1 else {
            SEED_RETRY_FIELD, "tpe_seed_supervised_settlement"}
        reservation = records[0]["run"].get(SEED_RETRY_FIELD)
        if (records[0]["run"]["attempt"] > 1 and isinstance(reservation, dict)
                and reservation.get("phase") == "preparation_failed"):
            source_allowed = {SEED_RETRY_FIELD}
        if (source_keys != source_allowed or child_keys != allowed
                or (_verification_claim is not None and records[1]["run"].get(SEED_RETRY_FIELD) != expected)):
            raise ValueError("seeded source/child has consumed or unsupported TPE settlement")
        return records

    before = observe()
    order = before[0]["order"]
    compiled = prepare_seeded_tpe_order(order, root / source_id, source_id)
    def source_proof():
        return inspect_seeded_source_stop(repository, root, source_id, cancellation_token=cancellation_token)
    stopped = source_proof()
    charged = (stopped["elapsed_seconds_upper_bound"] if before[0]["run"]["attempt"] == 1
               else stopped["charged_seconds"])
    limit = compiled["timeout_seconds"]
    if charged >= limit:
        raise TimeoutError("seeded source consumed its time budget")
    if observe() != before or source_proof() != stopped:
        raise ValueError("seeded retry authority changed during observation")
    return dict(version="seeded-tpe-source-authority-v1", source_run_id=source_id, child_run_id=child_id,
                order_id=order["order_id"], order_fingerprint=compiled["order_fingerprint"],
                authority_status="verified_lineage_and_stop", stopped=stopped,
                charged_seconds=charged, remaining_seconds=limit - charged,
                recovery_authorized=False, reservation_performed=False,
                pending_checks=["search_journal_and_numerical_progress", "retry_budget_transaction",
                                "checkpoint_import", "single_dispatch_recheck"])
