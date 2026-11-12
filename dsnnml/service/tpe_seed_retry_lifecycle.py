"""One-shot internal seeded child lifecycle; no admission or redispatch."""

from pathlib import Path

from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT
from dsnnml.service.tpe_seed_authority import (
    capture_seeded_retry_chain,
    require_seeded_training_ancestors,
)
from dsnnml.service.tpe_seed_completion import complete_seeded_run
from dsnnml.service.tpe_seed_delivery_failure import close_seeded_delivery_failure
from dsnnml.service.tpe_seed_delivery_recovery import prepare_seeded_delivery_recovery
from dsnnml.service.tpe_seed_delivery_reservation import reserve_seeded_delivery
from dsnnml.service.tpe_seed_dispatch import execute_owned_seeded_retry
from dsnnml.service.tpe_seed_export_dispatch import execute_owned_seeded_export
from dsnnml.service.tpe_seed_preparation import prepare_seeded_retry
from dsnnml.service.tpe_seed_preparation_failure import close_seeded_preparation_failure
from dsnnml.service.tpe_seed_publication_dispatch import execute_owned_seeded_publication
from dsnnml.service.tpe_seed_reservation import reserve_seeded_retry
from dsnnml.service.tpe_seed_retry_failure import close_seeded_retry_training
from dsnnml.service.tpe_seed_settlement import SETTLEMENT_FIELD


def execute_seeded_retry_lifecycle(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    """Verify, resume and deliver a fresh running child once across generations.

    Each existing phase owns its evidence and cumulative accounting. Exceptions
    propagate unchanged; incomplete outcomes require coordination, never a
    blanket failed/succeeded write or automatic restart by this dispatcher.
    """
    authorities = capture_seeded_retry_chain(repository, jobs_root, source_id, child_id,
        _contract=SEEDED_CONTRACT, cancellation_token=cancellation_token)
    require_seeded_training_ancestors(authorities, allow_preparation=True, allow_delivery=True)
    if any(k.startswith("tpe_") for k in authorities[-1]["run"]):
        raise ValueError("seeded child lifecycle requires an unused child")
    root = Path(jobs_root).absolute() / child_id
    if (root.resolve(strict=True) != root
            or any(p.name.startswith(("tpe", "seeded-tpe")) for p in root.iterdir())
            or _decode(_read(root / "order.json")) != authorities[-1]["order"]
            or _decode(_read(root / "status.json")) != authorities[-1]["run"]):
        raise ValueError("seeded child lifecycle workspace differs or is consumed")
    if any(field in authorities[-2]["run"] for field in (
            "tpe_seed_export_settlement", "tpe_seed_root_export_settlement", "tpe_seed_delivery_recovery")):
        try:
            prepare_seeded_delivery_recovery(repository, jobs_root, source_id, child_id, cancellation_token=cancellation_token)
        except Exception as error:
            from dsnnml.service.tpe_seed_delivery_import_failure import (
                close_delivery_import_failure,
            )
            try:
                closed, _ = close_delivery_import_failure(repository, jobs_root, child_id,
                    error=(str(error) or type(error).__name__)[:1024])
                error.seeded_delivery_import_closed_run = closed
            except Exception as closing_error:
                error.seeded_delivery_import_close_error = str(closing_error)[:1000]
            raise
    else:
        _recover_training(repository, jobs_root, source_id, child_id, cancellation_token=cancellation_token)
    reserve_seeded_delivery(repository, jobs_root, child_id, cancellation_token=cancellation_token)
    try:
        execute_owned_seeded_export(repository, jobs_root, child_id, cancellation_token=cancellation_token)
    except Exception as error:
        try:
            closed, _ = close_seeded_delivery_failure(repository, jobs_root, child_id,
                error=(str(error) or type(error).__name__)[:1024])
            error.seeded_delivery_closed_run = closed
        except Exception as closing_error:
            error.seeded_delivery_close_error = str(closing_error)[:1000]
        raise
    try:
        execute_owned_seeded_publication(repository, jobs_root, child_id, cancellation_token=cancellation_token)
    except Exception as error:
        try:
            closed, _ = close_seeded_delivery_failure(repository, jobs_root, child_id,
                error=(str(error) or type(error).__name__)[:1024])
            error.seeded_delivery_closed_run = closed
        except Exception as closing_error:
            error.seeded_delivery_close_error = str(closing_error)[:1000]
        raise
    return complete_seeded_run(repository, jobs_root, child_id, cancellation_token=cancellation_token)


def _recover_training(repository, jobs_root, source_id, child_id, *, cancellation_token=None):
    reserve_seeded_retry(repository, jobs_root, source_id, child_id, cancellation_token=cancellation_token)
    try:
        prepare_seeded_retry(repository, jobs_root, source_id, child_id, cancellation_token=cancellation_token)
    except Exception as error:
        try:
            closed, _ = close_seeded_preparation_failure(repository, jobs_root, child_id,
                error=(str(error) or type(error).__name__)[:1024])
            error.seeded_preparation_closed_run = closed
        except Exception as closing_error:
            error.seeded_preparation_close_error = str(closing_error)[:1000]
        raise
    try:
        execute_owned_seeded_retry(repository, jobs_root, child_id, cancellation_token=cancellation_token)
    except Exception as error:
        # Closure owns its independent evidence check. The canceled training
        # token must not prevent recording an already proven stopped outcome.
        try:
            bill = repository.get_run(child_id).get(SETTLEMENT_FIELD)
            phase = bill.get("phase") if isinstance(bill, dict) else None
            outcome = {"execution_failed": "failed", "execution_canceled": "canceled",
                       "preclaim_stopped": "interrupted", "execution_interrupted": "interrupted"}.get(phase)
            if outcome is None:
                raise ValueError("seeded training exception lacks a supported supervised settlement")
            closed, _ = close_seeded_retry_training(repository, jobs_root, child_id,
                outcome=outcome, error=(str(error) or type(error).__name__)[:1024])
            error.seeded_retry_closed_run = closed
        except Exception as closing_error:
            error.seeded_retry_close_error = str(closing_error)[:1000]
        raise
