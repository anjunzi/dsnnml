"""Algorithm-supervisor exit receipts; no client file paths or approval flags.

Only a trusted parent that observed its owned process tree may call persist.
Shape validation is not an independent proof of OS ownership. The configured
jobs root must be writable only by algorithm service/maintenance principals.
"""

import hashlib
import json
import math
import os
import tempfile
from pathlib import Path

from dsnnml.service.cnn_control_budget import FIELD, _digest, _identity, _validate
from dsnnml.service.cnn_control_preview_owner import _validate_stopped
from dsnnml.service.cnn_search_exit_evidence import _object, _read
from dsnnml.service.order_repository import OrderConflictError, ProductionOrderRepository
from dsnnml.training.parameter_control import _real

_KEYS = ("operation_id", "attempt_run_id", "request_sha256", "reserved_ms")


def _path(jobs_root, root_id, operation_id):
    for identifier in (root_id, operation_id):
        _identity(ProductionOrderRepository, identifier)
    return Path(jobs_root).absolute() / "control-budget-exits" / root_id / operation_id / "exit.json"


def _charge(stopped):
    _validate_stopped(stopped)
    milliseconds = stopped["elapsed_seconds"] * 1000
    if not _real(milliseconds):
        raise ValueError("control budget elapsed overflow")
    return math.ceil(milliseconds)


def persist_control_budget_exit(repository, root_id, operation_id, request, stopped):
    """Exclusive fsynced receipt, after owned-tree stop; never worker metadata.

    Success/failed/timeout/canceled exits all have measured charges. A partial
    write remains private and cannot be read as a completed receipt.
    """
    path = _path(repository.jobs_dir, root_id, operation_id)
    if type(request) is not bytes or not 0 < len(request) <= 8 * 1024 * 1024:
        raise ValueError("invalid control budget request")
    _charge(stopped)
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        record = repository._run_with_order(connection, root_id)
        if record is None or FIELD not in record["run"]:
            raise OrderConflictError("control budget missing")
        ledger = record["run"][FIELD]
        _validate(ledger, ledger["binding"])
        if ledger["binding"]["root_run_id"] != root_id or ledger["binding"]["order_sha256"] != _digest(record["order"]):
            raise OrderConflictError("control budget root binding differs")
        operation = ledger["operations"].get(operation_id)
        if (operation is None or operation["state"] != "started" or ledger["active"] != operation_id
                or hashlib.sha256(request).hexdigest() != operation["request_sha256"]):
            raise OrderConflictError("control budget exit owner/request differs")
        value = {"contract": "cnn-control-budget-exit-v1", "binding": ledger["binding"],
                 "operation": {key: operation[key] for key in _KEYS}, "stopped": stopped, "training_ready": False}
        raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
        if len(raw) > 16384:
            raise ValueError("control budget exit receipt too large")
        directory = path.parent.parent
        directory.mkdir(parents=True, exist_ok=True)
        if directory.resolve(strict=True) != directory:
            raise ValueError("control budget exit directory redirects")
        with tempfile.TemporaryDirectory(prefix=".pending-exit-", dir=str(directory)) as temporary:
            stage = Path(temporary)
            with (stage / "exit.json").open("xb") as stream:
                stream.write(raw)
                stream.flush()
                os.fsync(stream.fileno())
            # A final nonempty directory cannot be overwritten by another
            # receipt. Failed fsync never publishes a plausible final file.
            os.rename(str(stage), str(path.parent))
    return path


def read_control_budget_exit(jobs_root, binding, operation):
    path = _path(jobs_root, binding["root_run_id"], operation["operation_id"])
    raw = _read(path, 16384)
    try:
        value = json.loads(raw, object_pairs_hook=_object)
        if (type(value) is not dict or value.keys() != {"contract", "binding", "operation", "stopped", "training_ready"}
                or value["contract"] != "cnn-control-budget-exit-v1" or _digest(value["binding"]) != _digest(binding)
                or _digest(value["operation"]) != _digest({key: operation[key] for key in _KEYS})
                or value["training_ready"] is not False):
            raise ValueError("control budget exit binding differs")
        charge = _charge(value["stopped"])
        if _read(path, 16384) != raw:
            raise ValueError("control budget exit changed during read")
    except (TypeError, KeyError, RecursionError) as error:
        raise ValueError("invalid control budget exit receipt") from error
    return {"receipt_sha256": hashlib.sha256(raw).hexdigest(), "charged_ms": charge}
