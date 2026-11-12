"""Persistent preview ownership for one trusted service registry root.

An OS lock serializes supervisors. Its disappearance NEVER proves a child
stopped: an unfinished marker still fences work after restart. Only the owned
supervisor's durable stopped receipt permits automatic marker reconciliation.
"""

import hashlib
import json
import os
import uuid
from pathlib import Path

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service.anomaly_preview_process import PreviewOwnershipUnknown, run_owned_preview
from dsnnml.service.cnn_search_exit_evidence import _object, _read
from dsnnml.service.cnn_search_supervision import validate_tree_observation
from dsnnml.service.sensitivity_owner_lock import AnalysisOwnerLock
from dsnnml.training.parameter_control import _real


class ControlPreviewBusy(ValueError):
    pass


def _write(path, value):
    with path.open("xb") as stream:
        stream.write(json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode())
        stream.flush()
        os.fsync(stream.fileno())


def _validate_stopped(stopped):
    if (type(stopped) is not dict or set(stopped) not in (
            {"tree", "timed_out", "elapsed_seconds"}, {"tree", "timed_out", "elapsed_seconds", "canceled"})
            or type(stopped["timed_out"]) is not bool
            or "canceled" in stopped and type(stopped["canceled"]) is not bool
            or not _real(stopped["elapsed_seconds"]) or stopped["elapsed_seconds"] < 0):
        raise ValueError("invalid control preview exit")
    tree = stopped["tree"]
    validate_tree_observation(tree, tree.get("exitcode") if isinstance(tree, dict) else None, allow_success=True)


def _reconcile(root):
    marker = root / "active.json"
    if not marker.exists():
        return
    try:
        raw = _read(marker, 4096)
        owner = json.loads(raw, object_pairs_hook=_object)
        if (type(owner) is not dict or owner.keys() != {"contract", "operation_id", "request_sha256"}
                or owner["contract"] != "cnn-control-preview-owner-v1"
                or type(owner["operation_id"]) is not str or len(owner["operation_id"]) != 32
                or any(c not in "0123456789abcdef" for c in owner["operation_id"])
                or type(owner["request_sha256"]) is not str or len(owner["request_sha256"]) != 64
                or any(c not in "0123456789abcdef" for c in owner["request_sha256"])):
            raise ValueError("invalid ownership marker")
        receipt = json.loads(_read(root / (owner["operation_id"] + ".exit.json"), 16384), object_pairs_hook=_object)
        if type(receipt) is not dict or receipt.keys() != {"owner", "stopped"} or receipt["owner"] != owner:
            raise ValueError("exit binding differs")
        _validate_stopped(receipt["stopped"])
        if _read(marker, 4096) != raw:
            raise ValueError("ownership changed")
        marker.unlink()  # OS lock held; remove only this proved-stopped pointer.
    except (OSError, ValueError, TypeError, KeyError, RecursionError) as error:
        raise PreviewOwnershipUnknown("persistent control preview exit unproven") from error


def run_persistent_control_preview(root, command, *, request, timeout, cancellation_token=None):
    """Trusted supervisor entrypoint; not callable with client commands/roots.

    Retains receipts for audit. No TTL, PID probing, stale-lock deletion or
    refund. An unknown/partial receipt requires operator investigation.
    """
    if type(request) is not bytes or len(request) > 2 * 1024 * 1024:
        raise ValueError("control preview request bounds")
    if not _real(timeout) or not 0 < timeout <= 45:
        raise ValueError("control preview timeout bounds")
    if cancellation_token is not None:
        if not isinstance(cancellation_token, CancellationToken):
            raise ValueError("invalid control preview cancellation")
        cancellation_token.raise_if_requested("persistent_control_preview_before_claim")
    root = Path(root).absolute()
    if root.resolve() != root:
        raise ValueError("control preview owner directory redirects")
    root.mkdir(parents=True, exist_ok=True)
    if root.resolve(strict=True) != root:
        raise ValueError("control preview owner directory redirects")
    try:
        lock = AnalysisOwnerLock(root / "supervisor.lock")
    except OSError as error:
        raise ControlPreviewBusy("control preview owner is busy or unavailable") from error
    try:
        _reconcile(root)
        owner = {"contract": "cnn-control-preview-owner-v1", "operation_id": uuid.uuid4().hex,
                 "request_sha256": hashlib.sha256(request).hexdigest()}
        _write(root / "active.json", owner)
        # Once intent is durable, any exception conservatively keeps it. This
        # includes a cancellation racing the supervisor's pre-spawn check.
        stopped = run_owned_preview(command, request=request, timeout=timeout, cancellation_token=cancellation_token)
        _validate_stopped(stopped)
        _write(root / (owner["operation_id"] + ".exit.json"), {"owner": owner, "stopped": stopped})
        _reconcile(root)
        return stopped
    finally:
        lock.close()
