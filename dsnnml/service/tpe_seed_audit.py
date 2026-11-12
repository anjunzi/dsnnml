"""Operation-local seeded proof reuse guarded by all ancestor bytes and identity."""

from functools import wraps
from pathlib import Path

from dsnnml.service.tpe_delivery_audit import (
    _CacheUnavailable,
    _check,
    _reuse_observation,
    _tree,
    audit_scope,
)


def reuse_seeded_export_read(function):
    """Reuse committed read-only export proofs with exact inputs and byte guards.

    Never covers writes, uncertain commits or a later finalization observation.
    Existing full validation remains the fallback when snapshots are unavailable.
    """
    @wraps(function)
    @audit_scope
    def wrapped(repository, request, order, reserved, *, cancellation_token=None,
                uncommitted=False, _publication_claim=None, _read_only=False, _closed_status=None):
        from dsnnml.service.tpe_journal import _bytes
        from dsnnml.service.tpe_seed_export_supervision import export_binding

        def complete():
            _check(cancellation_token)
            return function(repository, request, order, reserved, cancellation_token=cancellation_token,
                uncommitted=uncommitted, _publication_claim=_publication_claim,
                _read_only=_read_only, _closed_status=_closed_status)

        # Exact booleans preserve the underlying validator's rejection of 0/1.
        if _read_only is not True or uncommitted is not False:
            return complete()

        def arguments():
            _check(cancellation_token)
            root, binding = export_binding(request, order, reserved)
            return root, _bytes(dict(binding=binding, order=order, reserved=reserved,
                publication_claim=_publication_claim, closed_status=_closed_status))

        initial = arguments()
        root = initial[0]

        def observe():
            if arguments() != initial:
                raise ValueError("seeded export proof arguments changed")
            result = _snapshot(repository, root.parent, root.name, cancellation_token)
            if arguments() != initial:
                raise ValueError("seeded export proof arguments changed")
            return result

        key = (function, id(repository), str(root), initial[1], "seeded-export-read")
        return _reuse_observation(repository, key, complete, observe)
    return wrapped


def _snapshot(repository, jobs_root, run_id, token):
    from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
    from dsnnml.service.tpe_order_contract import SEEDED_CONTRACT, prepare_seeded_tpe_order
    from dsnnml.service.tpe_seed_retry_plan import seeded_search_identity

    root = Path(jobs_root).absolute()
    record = repository.get_run_with_order(run_id)
    authorities = capture_delivery_authorities(repository, record, _contract=SEEDED_CONTRACT,
                                                cancellation_token=token)
    try:
        trees = tuple((item["run"]["job_id"], _tree(root / item["run"]["job_id"], token)) for item in authorities)
    except TimeoutError:
        raise
    except OSError as error:
        raise _CacheUnavailable("seeded audit tree cannot be observed") from error
    compiled = prepare_seeded_tpe_order(record["order"], root / run_id, run_id)
    compiled["context"].cancellation_token = token
    identity = seeded_search_identity(compiled)
    if any(repository.get_run_with_order(item["run"]["job_id"]) != item for item in authorities):
        raise ValueError("seeded proof ancestry changed during snapshot")
    return authorities, trees, identity


def reuse_seeded_evidence(function):
    """Reuse read-only stopped evidence only, never a claim, import or settlement."""
    @wraps(function)
    @audit_scope
    def wrapped(repository, jobs_root, run_id, *, cancellation_token=None, **modes):
        if set(modes) - {"_closed"} or any(type(value) is not bool for value in modes.values()):
            raise TypeError("unsupported seeded proof reuse mode")
        def complete():
            _check(cancellation_token)
            return function(repository, jobs_root, run_id, cancellation_token=cancellation_token, **modes)
        key = (function, id(repository), str(Path(jobs_root).absolute()), run_id, tuple(sorted(modes.items())))
        return _reuse_observation(repository, key, complete,
            lambda: _snapshot(repository, jobs_root, run_id, cancellation_token))
    return wrapped


def reuse_seeded_import_evidence(function):
    """Reuse only read-only import proofs with exact historical phase bindings."""
    @wraps(function)
    @audit_scope
    def wrapped(repository, jobs_root, run_id, *, cancellation_token=None,
                _delivery_claim=None, _publication_claim=None, _closed_status=None):
        from dsnnml.service.tpe_journal import _bytes

        modes = dict(_delivery_claim=_delivery_claim, _publication_claim=_publication_claim,
                     _closed_status=_closed_status)
        encoded = _bytes(modes)
        key = (function, id(repository), str(Path(jobs_root).absolute()), run_id, encoded)

        def complete():
            _check(cancellation_token)
            return function(repository, jobs_root, run_id, cancellation_token=cancellation_token, **modes)

        def observe():
            if _bytes(modes) != encoded:
                raise ValueError("seeded import proof phase binding changed")
            result = _snapshot(repository, jobs_root, run_id, cancellation_token)
            if _bytes(modes) != encoded:
                raise ValueError("seeded import proof phase binding changed")
            return result

        return _reuse_observation(repository, key, complete, observe)
    return wrapped
