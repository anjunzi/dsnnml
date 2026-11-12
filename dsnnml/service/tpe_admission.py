"""Internal root-order admission; previews are not dispatch or data certificates."""

import copy
import hashlib
import os
import re

from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_manager import require_tpe_runtime
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    SEEDED_CONTRACT,
    prepare_multi_tpe_order,
    prepare_seeded_tpe_order,
    prepare_tpe_order,
)


def preview(manager, order, *, _seeded=False):
    """Read-only configuration/runtime inspection, using an existing workspace."""
    return _preview(manager, order, prepare_seeded_tpe_order if _seeded else prepare_tpe_order,
                    SEEDED_CONTRACT if _seeded else CONTRACT)


def preview_multi(manager, order):
    """Internal vector preview only; no data observation, registration or dispatch."""
    return _preview(manager, order, prepare_multi_tpe_order, MULTI_CONTRACT)


def _preview(manager, order, compiler, contract):
    owned = copy.deepcopy(order)
    allowed = {"order_id", "name", "created_by", "recipe_snapshot", "data_bindings", "device",
               "requested_delivery_format", "delivery_options", "initialization_policy", "acceptance_criteria"}
    if not isinstance(owned, dict) or set(owned) - allowed or owned.get("delivery_options", {}) != {}:
        raise ValueError("TPE root admission requires its ordinary order fields and empty delivery options")
    versions = require_tpe_runtime(manager)
    compiled = compiler(owned, manager.jobs_dir, "tpe-preview")
    return {"contract": contract, "configuration_valid": True, "runtime_versions": versions,
            "order_fingerprint": compiled["order_fingerprint"], "data_validation": "not_performed",
            "dispatch_authorized": False, "writes_performed": False}


def submit(manager, order, *, idempotency_key, allowed_roots=None, _seeded=False):
    """Trusted internal entry. Replays return the original root, never dispatch."""
    return _submit(manager, order, idempotency_key=idempotency_key, allowed_roots=allowed_roots,
                   _seeded=_seeded)


def submit_multi(manager, order, *, idempotency_key, allowed_roots=None):
    """Internal vector root admission; no public route or operator gate implied."""
    return _submit(manager, order, idempotency_key=idempotency_key, allowed_roots=allowed_roots,
                   _multi=True)


def _submit(manager, order, *, idempotency_key, allowed_roots, _seeded=False, _multi=False):
    if not isinstance(idempotency_key, str) or not idempotency_key.strip() or len(idempotency_key) > 128:
        raise ValueError("TPE submission requires a nonblank bounded idempotency key")
    owned = copy.deepcopy(order)
    options = {"_multi": True} if _multi else {"_seeded": True} if _seeded else {}
    contract = MULTI_CONTRACT if _multi else SEEDED_CONTRACT if _seeded else CONTRACT

    def configuration():
        return preview_multi(manager, owned) if _multi else preview(manager, owned, **options)

    report = configuration()
    compiler = prepare_multi_tpe_order if _multi else prepare_seeded_tpe_order if _seeded else prepare_tpe_order
    compiled = compiler(owned, manager.jobs_dir, "tpe-preview")
    checksum = compiled["context"].inputs["training_data"].checksum
    if not isinstance(checksum, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", checksum):
        raise ValueError("TPE submission requires canonical sha256:<64 lowercase hex> dataset checksum")
    run_id = ("multi-tpe-" if _multi else "seeded-tpe-" if _seeded else "tpe-") + report["order_fingerprint"][:24]
    fingerprint = manager._orders.request_fingerprint(owned, device="cpu", delivery_options={})
    with manager._order_submit_lock:
        # Preview results are observational, not reusable admission tickets.
        configuration()
        existing = manager._orders.get_run_with_order(run_id)
        if existing is not None and (existing["order"] != owned
                or existing["run"].get("internal_execution_contract") != contract
                or existing["run"].get("root_job_id") != run_id or existing["run"].get("attempt") != 1):
            raise OrderConflictError("TPE root identity already belongs to another lifecycle")
        if existing is None and os.path.lexists(manager.jobs_dir / run_id):
            raise OrderConflictError("TPE workspace exists without its root authority")
        if existing is None:
            from dsnnml.service.tpe_data_preview import inspect_isolated

            observed = (inspect_isolated(manager, owned, **options) if allowed_roots is None else
                        inspect_isolated(manager, owned, allowed_roots=allowed_roots, **options))
            if (observed.get("data_validation") != "observed_valid"
                    or observed.get("contract") != contract
                    or observed.get("dataset_sha256") != checksum[7:]
                    or observed.get("order_fingerprint") != report["order_fingerprint"]
                    or observed.get("dispatch_authorized") is not False):
                raise ValueError("TPE submission data observation differs from frozen order")
        initial = manager._new_submission_info(device="cpu", job_id=run_id, delivery_options={}, production_order=owned)
        initial["internal_execution_contract"] = contract
        _, replayed = manager._orders.reserve(order=owned, job_id=run_id, request_fingerprint=fingerprint,
                                             idempotency_key=idempotency_key, initial_run=initial)
        if replayed:
            current = manager._orders.get_run_with_order(run_id)
            if (current is None or current["order"] != owned
                    or current["run"].get("internal_execution_contract") != contract):
                raise OrderConflictError("TPE replay has no matching original root")
            return current["run"], True
        return manager._enqueue_run(initial, owned, reserved=True), False


def inspect_data(manager, order):
    """Observe bounded local grid bytes; never reuse this report as a lease."""
    owned = copy.deepcopy(order)
    report = preview(manager, owned)
    return {**report, **_inspect_data(owned, manager.jobs_dir)}


def _inspect_data(owned, workspace, *, _compiler=prepare_tpe_order):
    """Shared observation body, including the trusted isolated worker."""
    from dsnnml.domain.cnn_sample_provenance import validate_dataset_rows
    from dsnnml.service.cnn_search_evidence import _regular_file
    from dsnnml.training.cnn_data import MAX_UNCOMPRESSED_BYTES, load_cnn_dataset

    compiled = _compiler(owned, workspace, "tpe-preview")
    artifact = compiled["context"].inputs["training_data"]
    path = artifact.local_path(verify_checksum=False)
    if (artifact.format and artifact.format.lower() not in {"npz", "application/x-npz"}
            or artifact.metadata.get("contract_id", "grid-supervised-v1") != "grid-supervised-v1"
            or path is None or path.suffix.lower() != ".npz"):
        raise ValueError("TPE data inspection requires local grid-supervised-v1 NPZ")

    def digest():
        source = _regular_file(path)
        total, result = 0, hashlib.sha256()
        with source.open("rb") as stream:
            while True:
                block = stream.read(1024 * 1024)
                if not block:
                    break
                total += len(block)
                if total > MAX_UNCOMPRESSED_BYTES:
                    raise ValueError("TPE inspection compressed data exceeds byte bounds")
                result.update(block)
        return result.hexdigest()

    before = digest()
    if artifact.checksum and artifact.checksum.split(":")[-1].lower() != before:
        raise ValueError("TPE training_data checksum mismatch")
    data = load_cnn_dataset(path, compiled["parameters"])
    validate_dataset_rows(artifact, data)
    if digest() != before:
        raise ValueError("TPE dataset changed during inspection")
    return {"data_validation": "observed_valid", "dataset_sha256": before,
            "split_rows": {split: int(getattr(data, split + "_grids").shape[0])
                           for split in ("train", "validation", "test")},
            "input_channels": data.in_channels, "output_variables": data.n_outputs,
            "spatial_shape": list(data.spatial_shape), "data_identity_reserved": False}
