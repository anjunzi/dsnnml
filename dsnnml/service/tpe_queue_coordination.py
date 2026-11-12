"""Explicit local requeue of an unused pending TPE Run, never recovery."""

import copy
import re

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_admission import preview
from dsnnml.service.tpe_attempt_evidence import _decode, _read
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_order_contract import CONTRACT, prepare_tpe_order


def _unused_workspace(manager, record):
    run = record["run"]
    root = manager.jobs_dir / run["job_id"]
    if root.resolve(strict=True) != root or {p.name for p in root.iterdir()} != {"order.json", "status.json"}:
        raise ValueError("TPE requeue requires an intact unused workspace; no repair or receipt replay")
    if (_decode(_read(root / "order.json")) != record["order"]
            or _decode(_read(root / "status.json")) != run):
        raise ValueError("TPE requeue frozen replicas differ from authority")


def requeue_pending(manager, run_id):
    """Queue once locally; the existing queue CAS alone grants execution.

    Missing replicas, any transition/worker evidence, stale local ownership,
    and non-pending states require separate coordination. This function never
    changes durable status, creates a Run, repairs files or resets budgets.
    Multiple managers still compete through the original queue transition.
    """
    with manager._lock:
        record = manager._orders.get_run_with_order(run_id)
        if record is None:
            raise KeyError(run_id)
        run = record["run"]
        if (run.get("job_id") != run_id or run.get("status") != "pending"
                or run.get("internal_execution_contract") != CONTRACT or run.get("device") != "cpu"
                or any(key.startswith("tpe_") for key in run)):
            raise ValueError("TPE requeue requires an unused actual pending Run")
        preview(manager, record["order"])
        compiled = prepare_tpe_order(record["order"], manager.jobs_dir, "tpe-preview")
        checksum = compiled["context"].inputs["training_data"].checksum
        if not isinstance(checksum, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", checksum):
            raise ValueError("TPE requeue requires its frozen canonical dataset checksum")
        authorities = capture_delivery_authorities(manager._orders, record)
        with manager._orders._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            manager._orders._assert_authority(connection, authorities)
            _unused_workspace(manager, record)
            future = manager._futures.get(run_id)
            token = manager._cancel_tokens.get(run_id)
            if future is not None or token is not None:
                if future is not None and not future.done() and token is not None and not token.is_requested:
                    return {"run": copy.deepcopy(run), "enqueued": False}
                raise OrderConflictError("TPE requeue has unresolved local ownership")
            token = CancellationToken()
            # _run cannot enter its queue transition until this manager lock
            # is released. Failed submit leaves no local ownership markers.
            future = manager._pool.submit(manager._run, run_id, run["device"],
                                          dict(run["delivery_options"]), copy.deepcopy(record["order"]),
                                          run["source_job_id"], token)
            manager._jobs[run_id] = copy.deepcopy(run)
            manager._cancel_tokens[run_id] = token
            manager._futures[run_id] = future
        return {"run": copy.deepcopy(run), "enqueued": True}
