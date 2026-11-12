"""Persist parent-observed preview exit evidence, not recovery permission."""

import hashlib
import json
import os
from pathlib import Path

from dsnnml.service.anomaly_search_recovery_plan import _number
from dsnnml.service.cnn_search_exit_evidence import _object, _read
from dsnnml.service.cnn_search_supervision import validate_tree_observation
from dsnnml.service.order_repository import ProductionOrderRepository


def _validate_reservation(value):
    if (not isinstance(value, dict) or set(value) != {
            "root_run_id", "source_run_id", "operation_id", "prior_charged_seconds", "reserved_seconds"}
            or any(not ProductionOrderRepository._valid_id(value[key])
                   for key in ("root_run_id", "source_run_id", "operation_id"))
            or not _number(value["prior_charged_seconds"]) or not _number(value["reserved_seconds"])
            or not 0 < value["reserved_seconds"] <= 45):
        raise ValueError("invalid preview receipt reservation")


def persist_preview_exit(jobs_root, reservation, request, stopped):
    """Exclusive per-operation receipt; a partial write must fail closed on read.

Stored outside immutable source Run artifacts. A request digest binds the
observed authority snapshot; callers must additionally check current ownership.
"""
    _validate_reservation(reservation)
    if (not isinstance(request, bytes) or len(request) > 8 * 1024 * 1024 or not isinstance(stopped, dict)
            or set(stopped) != {"tree", "timed_out", "elapsed_seconds"}
            or type(stopped["timed_out"]) is not bool or not _number(stopped["elapsed_seconds"])):
        raise ValueError("invalid preview exit evidence")
    tree = stopped["tree"]
    validate_tree_observation(tree, tree.get("exitcode") if isinstance(tree, dict) else None, allow_success=True)
    root = Path(jobs_root).absolute()
    directory = root / "preview-exits" / reservation["root_run_id"]
    directory.mkdir(parents=True, exist_ok=True)
    if directory.resolve(strict=True) != directory:
        raise ValueError("preview evidence directory redirects")
    value = dict(schema_version="1.0", reservation=reservation,
                 request_sha256=hashlib.sha256(request).hexdigest(), stopped=stopped,
                 recovery_authorized=False)
    raw = json.dumps(value, sort_keys=True, allow_nan=False).encode()
    if len(raw) > 16384:
        raise ValueError("preview exit evidence exceeds bounds")
    path = directory / (reservation["operation_id"] + ".json")
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return path


def inspect_preview_exit(jobs_root, reservation, request):
    """Bounded strict read tied to a freshly reconstructed authoritative request."""
    _validate_reservation(reservation)
    if not isinstance(request, bytes) or len(request) > 8 * 1024 * 1024:
        raise ValueError("invalid preview exit binding")
    path = (Path(jobs_root).absolute() / "preview-exits" / reservation["root_run_id"]
            / (reservation["operation_id"] + ".json"))
    raw = _read(path, 16384)
    try:
        value = json.loads(raw, object_pairs_hook=_object)
    except RecursionError as error:
        raise ValueError("preview receipt JSON nesting exceeds bounds") from error
    if (not isinstance(value, dict) or set(value) != {
            "schema_version", "reservation", "request_sha256", "stopped", "recovery_authorized"}
            or value["schema_version"] != "1.0" or value["reservation"] != reservation
            or value["request_sha256"] != hashlib.sha256(request).hexdigest()
            or value["recovery_authorized"] is not False):
        raise ValueError("preview exit binding differs")
    _validate_reservation(value["reservation"])
    stopped = value["stopped"]
    if (not isinstance(stopped, dict) or set(stopped) != {"tree", "timed_out", "elapsed_seconds"}
            or type(stopped["timed_out"]) is not bool or not _number(stopped["elapsed_seconds"])):
        raise ValueError("invalid preview stopped observation")
    tree = stopped["tree"]
    validate_tree_observation(tree, tree.get("exitcode") if isinstance(tree, dict) else None, allow_success=True)
    if _read(path, 16384) != raw:
        raise ValueError("preview exit changed during observation")
    return {**value, "receipt_sha256": hashlib.sha256(raw).hexdigest()}
