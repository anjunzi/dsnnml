"""Delivery consumes either this Run's training or a proved inherited search."""

from pathlib import Path

from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_seed_settlement import SETTLEMENT_FIELD, settle_seeded_retry

RECOVERY_FIELD = "tpe_seed_delivery_recovery"


def delivery_source_bill(run):
    """Select a ledger, not prove it or authorize delivery."""
    if RECOVERY_FIELD in run:
        if SETTLEMENT_FIELD in run or "tpe_seed_recovery_reservation" in run:
            raise ValueError("delivery-only Run must not claim local training")
        return run[RECOVERY_FIELD]
    return run.get(SETTLEMENT_FIELD)


def inspect_delivery_source(repository, request, order, *, cancellation_token=None,
                            _delivery_claim=None, _publication_claim=None, _read_only=False, _closed_status=None):
    root = Path(request.runtime.local_workspace()).absolute()
    run = repository.get_run_with_order(root.name)["run"]
    delivery_source_bill(run)
    if RECOVERY_FIELD in run:
        from dsnnml.service.tpe_seed_delivery_recovery import inspect_seeded_delivery_recovery
        return inspect_seeded_delivery_recovery(repository, root.parent, root.name,
            cancellation_token=cancellation_token, _delivery_claim=_delivery_claim,
            _publication_claim=_publication_claim, _closed_status=_closed_status)
    return settle_seeded_retry(repository, request, order,
        _decode(_read(root / "seeded-tpe-retry-prepared.json")), cancellation_token=cancellation_token,
        _delivery_claim=_delivery_claim, _publication_claim=_publication_claim,
        _read_only=_read_only, _closed_status=_closed_status)
