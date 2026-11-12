"""Operator-gated public-request adapter; HTTP routing is a separate gate."""

from dsnnml.service.tpe_admission import submit, submit_multi
from dsnnml.service.tpe_data_access import normalize_data_roots
from dsnnml.service.tpe_multi_submission_schema import MultiTPEOrderSubmit
from dsnnml.service.tpe_retry_admission import submit_retry
from dsnnml.service.tpe_seed_submission_schema import SeededTPEOrderSubmit
from dsnnml.service.tpe_submission_schema import TPEOrderSubmit, TPERetryRequest


class TPESubmissionDisabled(ValueError):
    """Operator has not enabled submission with an approved data scope."""


class TPERetrySourceMissing(KeyError):
    """No actual source Run exists."""


class TPERetryNotAvailable(ValueError):
    """Actual source state or contract cannot enter TPE failure recovery."""


def retry_multi_configured(manager, source_id, body, *, enabled, data_roots):
    """Separate trusted vector recovery gate; replay never grants dispatch."""
    from dsnnml.service.tpe_manager import enqueue_registered_multi_retry
    from dsnnml.service.tpe_multi_retry_admission import register_multi_retry
    from dsnnml.service.tpe_order_contract import MULTI_CONTRACT

    if enabled is not True:
        raise TPESubmissionDisabled("vector recovery requires explicit operator enablement")
    roots = normalize_data_roots(data_roots)
    if not roots:
        raise TPESubmissionDisabled("vector recovery requires approved directories")
    if not isinstance(body, TPERetryRequest):
        raise TypeError("vector recovery requires its validated request model")
    checked = TPERetryRequest.model_validate(body.model_dump())
    source = manager._orders.get_run(source_id)
    if source is None:
        raise TPERetrySourceMissing(source_id)
    if (source.get("status") != "failed" or source.get("internal_execution_contract") != MULTI_CONTRACT
            or type(source.get("attempt")) is not int or source["attempt"] < 1):
        raise TPERetryNotAvailable("vector recovery requires an actual failed vector source")
    # Registration owns full ancestry/evidence/scope validation and its atomic
    # comparison. Do not manufacture another permit or retry a committed Run.
    info, replayed = register_multi_retry(manager, source_id, idempotency_key=checked.idempotency_key,
                                          reason=checked.reason, allowed_roots=roots)
    if not replayed:
        enqueue_registered_multi_retry(manager, info["job_id"])
    return manager._orders.get_run(info["job_id"]), replayed


def retry_seeded_configured(manager, source_id, body, *, enabled, data_roots):
    """Closed training recovery; committed replays never enqueue again."""
    from dsnnml.service.tpe_manager import enqueue_registered_seeded_retry
    from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT
    from dsnnml.service.tpe_retry_admission import register_seeded_retry

    if enabled is not True:
        raise TPESubmissionDisabled("seeded recovery requires explicit operator enablement")
    roots = normalize_data_roots(data_roots)
    if not roots:
        raise TPESubmissionDisabled("seeded recovery requires approved directories")
    if not isinstance(body, TPERetryRequest):
        raise TypeError("seeded recovery requires its validated request model")
    checked = TPERetryRequest.model_validate(body.model_dump())
    source = manager._orders.get_run(source_id)
    if source is None:
        raise TPERetrySourceMissing(source_id)
    if (source.get("status") != "failed" or source.get("internal_execution_contract") != SEEDED_CONTRACT
            or type(source.get("attempt")) is not int or source["attempt"] < 1):
        raise TPERetryNotAvailable("seeded recovery requires a failed training source")
    from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
    from dsnnml.service.tpe_seed_authority import require_seeded_training_ancestors
    try:
        ancestors = capture_delivery_authorities(manager._orders,
            manager._orders.get_run_with_order(source_id), _contract=SEEDED_CONTRACT)
        require_seeded_training_ancestors(ancestors, include_current=True, allow_preparation=True, allow_delivery=True)
    except ValueError as error:
        raise TPERetryNotAvailable(str(error)) from error
    info, replayed = register_seeded_retry(manager, source_id, idempotency_key=checked.idempotency_key,
        reason=checked.reason, allowed_roots=roots)
    if not replayed:
        enqueue_registered_seeded_retry(manager, info["job_id"])
    return manager._orders.get_run(info["job_id"]), replayed


def retry_configured(manager, source_id, body, *, enabled, data_roots):
    """New child checks current scope; replay never reopens frozen data."""
    if enabled is not True:
        raise TPESubmissionDisabled("TPE retry requires explicit operator enablement")
    roots = normalize_data_roots(data_roots)
    if not roots:
        raise TPESubmissionDisabled("TPE retry requires configured data directories")
    if not isinstance(body, TPERetryRequest):
        raise TypeError("TPE retry requires its validated request model")
    checked = TPERetryRequest.model_validate(body.model_dump())
    source = manager._orders.get_run(source_id)
    if source is None:
        raise TPERetrySourceMissing(source_id)
    if source.get("status") != "failed" or source.get("internal_execution_contract") != "cnn-tpe-order-v1":
        raise TPERetryNotAvailable("TPE retry requires an actual failed TPE source")
    return submit_retry(manager, source_id, idempotency_key=checked.idempotency_key,
                        reason=checked.reason, allowed_roots=roots)


def submit_configured(manager, body, *, enabled, data_roots):
    """Use the existing atomic admission and owned data checks, not a ticket.

    The two policy arguments are service configuration, never request fields.
    Replay returns the frozen Run; it does not reopen or reauthorize data reads.
    """
    return _submit_configured(manager, body, enabled=enabled, data_roots=data_roots, seeded=False)


def submit_seeded_configured(manager, body, *, enabled, data_roots):
    """Separate operator gate for seeded roots, never enabled by the single-seed flag."""
    return _submit_configured(manager, body, enabled=enabled, data_roots=data_roots, seeded=True)


def submit_multi_configured(manager, body, *, enabled, data_roots):
    """Separate trusted vector gate; importing this adapter opens no route."""
    return _submit_configured(manager, body, enabled=enabled, data_roots=data_roots, seeded=False, multi=True)


def _submit_configured(manager, body, *, enabled, data_roots, seeded, multi=False):
    if enabled is not True:
        raise TPESubmissionDisabled("TPE submission requires explicit operator enablement")
    roots = normalize_data_roots(data_roots)
    if not roots:
        raise TPESubmissionDisabled("TPE submission requires configured data directories")
    model = MultiTPEOrderSubmit if multi else SeededTPEOrderSubmit if seeded else TPEOrderSubmit
    if not isinstance(body, model):
        raise TypeError("TPE public admission requires its validated request model")
    # Revalidate at this seam as a model object may have been mutated after
    # construction; never let model_construct skip the request contract.
    raw = body.model_dump()
    if body.training_control is None and "training_control" not in body.model_fields_set:
        raw.pop("training_control")
    checked = model.model_validate(raw)
    options = {"_seeded": True} if seeded else {}
    operation = submit_multi if multi else submit
    return operation(manager, checked.frozen_order(), idempotency_key=checked.idempotency_key, allowed_roots=roots, **options)
