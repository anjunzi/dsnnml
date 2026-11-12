"""Internal retry registration; owned verification still precedes all training."""

import hashlib
import os
import re

from dsnnml.service.order_repository import OrderConflictError, _fingerprint
from dsnnml.service.tpe_admission import preview
from dsnnml.service.tpe_attempt_evidence import _decode, _read, _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_delivery_audit import audit_scope
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_failure_completion import _digest, _final
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    SEEDED_CONTRACT,
    prepare_seeded_tpe_order,
    prepare_tpe_order,
)


def register_seeded_retry(manager, source_id, *, idempotency_key, allowed_roots, reason=""):
    """Register a pending direct child only; never create its files or enqueue it.

    Admission has a separate cooperative 45-second observation limit; it is
    outside the search/delivery budget, like standalone preflight. The owning
    lifecycle must reverify numerical recovery, source authority and cumulative
    execution budgets before dispatching any training.
    """
    from dsnnml.service.tpe_data_access import authorize_order_data, normalize_data_roots
    from dsnnml.service.tpe_data_preview import inspect_isolated
    from dsnnml.service.tpe_seed_authority import require_seeded_training_ancestors
    from dsnnml.service.tpe_seed_delivery_failure import inspect_seeded_delivery_failure
    from dsnnml.service.tpe_seed_preparation_failure import inspect_seeded_preparation_failure
    from dsnnml.service.tpe_seed_retry_failure import inspect_closed_seeded_training_source
    from dsnnml.service.tpe_seed_root_failure import inspect_closed_seeded_retry_source

    if (not isinstance(idempotency_key, str) or not idempotency_key.strip() or len(idempotency_key) > 128
            or not isinstance(reason, str) or len(reason) > 500):
        raise ValueError("seeded retry requires bounded reason and nonblank idempotency key")
    roots = normalize_data_roots(allowed_roots)
    if not roots:
        raise ValueError("seeded retry requires operator-approved data directories")
    with manager._retry_lock:
        source = manager._orders.get_run_with_order(source_id)
        if source is None:
            raise KeyError(source_id)
        run, order = source["run"], source["order"]
        if (run.get("status") != "failed" or run.get("internal_execution_contract") != SEEDED_CONTRACT
                or type(run.get("attempt")) is not int or run["attempt"] < 1):
            raise ValueError("seeded retry requires a failed training source")
        authorities = capture_delivery_authorities(manager._orders, source, _contract=SEEDED_CONTRACT)
        require_seeded_training_ancestors(authorities, include_current=True, allow_preparation=True, allow_delivery=True)
        inspect_source = inspect_closed_seeded_retry_source if run["attempt"] == 1 else inspect_closed_seeded_training_source
        if run.get("tpe_seed_recovery_reservation", {}).get("phase") == "preparation_failed":
            from functools import partial
            inspect_source = partial(inspect_seeded_preparation_failure, _closed=True)
        if "tpe_seed_export_settlement" in run:
            from functools import partial
            inspect_source = partial(inspect_seeded_delivery_failure, _closed=True)
        if "tpe_seed_root_export_settlement" in run:
            from functools import partial

            from dsnnml.service.tpe_seed_root_delivery_failure import (
                inspect_seeded_root_delivery_failure,
            )
            inspect_source = partial(inspect_seeded_root_delivery_failure, _closed=True)
        if run.get("tpe_seed_delivery_recovery", {}).get("phase") == "import_failed":
            from functools import partial

            from dsnnml.service.tpe_seed_delivery_import_failure import (
                inspect_delivery_import_failure,
            )
            inspect_source = partial(inspect_delivery_import_failure, _closed=True)
        job_id = "retry-" + hashlib.sha256((source_id + "\0" + idempotency_key).encode()).hexdigest()[:20]
        lineage = dict(source_job_id=source_id, root_job_id=run["root_job_id"], attempt=run["attempt"] + 1,
                       retry_reason=reason, retry_idempotency_key=idempotency_key,
                       retry_request_fingerprint=_fingerprint({"source_job_id": source_id, "reason": reason}))
        proposed = manager._new_submission_info(device="cpu", job_id=job_id, delivery_options={},
                                               production_order=order, lineage=lineage)
        proposed["internal_execution_contract"] = SEEDED_CONTRACT
        if manager._orders.get_run(job_id) is None:
            deadline = _Deadline(45, None)
            if os.path.lexists(manager.jobs_dir / job_id):
                raise OrderConflictError("seeded retry workspace exists without child authority")
            @audit_scope
            def observe():
                # One synchronous read-only observation, never a persisted
                # permit. Reuse still fences every ancestor byte/record and
                # implementation identity. End the scope BEFORE SQLite writes.
                report = preview(manager, order, _seeded=True)
                deadline.raise_if_requested("seeded_admission_after_configuration")
                compiled = prepare_seeded_tpe_order(order, manager.jobs_dir, "tpe-preview")
                checksum = compiled["context"].inputs["training_data"].checksum
                if not isinstance(checksum, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", checksum):
                    raise ValueError("seeded retry requires frozen canonical data checksum")
                # Reconstructing historical proof also reads dataset bytes.
                # Enforce current scope before that read; the isolated observer
                # checks it again. Committed replay remains outside this block.
                authorize_order_data(order, roots)
                closed = inspect_source(manager._orders, manager.jobs_dir, source_id,
                                        cancellation_token=deadline)
                if ("tpe_seed_export_settlement" in run
                        or "tpe_seed_root_export_settlement" in run
                        or run.get("tpe_seed_delivery_recovery", {}).get("phase") == "import_failed"):
                    # Exhausted sources cannot consume a child identity. The
                    # owning lifecycle independently rechecks cumulative credit.
                    remaining = closed.get("remaining_seconds")
                    if not _seconds(remaining) or remaining <= 0:
                        raise ValueError("delivery recovery requires remaining source budget")
                deadline.raise_if_requested("seeded_admission_before_data")
                observed = inspect_isolated(manager, order, allowed_roots=roots, _seeded=True,
                    timeout_seconds=min(30., deadline.seconds - deadline.elapsed()))
                if (observed.get("contract") != SEEDED_CONTRACT or observed.get("data_validation") != "observed_valid"
                        or observed.get("dataset_sha256") != checksum[7:]
                        or observed.get("order_fingerprint") != report["order_fingerprint"]
                        or observed.get("dispatch_authorized") is not False):
                    raise ValueError("seeded retry data observation differs from frozen source")
                if inspect_source(manager._orders, manager.jobs_dir, source_id,
                                  cancellation_token=deadline) != closed:
                    raise ValueError("seeded retry source changed during data observation")

            observe()
            deadline.raise_if_requested("seeded_admission_before_registration")
        return manager._orders.reserve_retry(source=source, initial_run=proposed,
                                             authority_observations=authorities[:-1])


def _closed_source(manager, source, authorities):
    root = manager.jobs_dir / source["run"]["job_id"]
    if root.resolve(strict=True) != root or _decode(_read(root / "order.json")) != source["order"]:
        raise ValueError("TPE retry source workspace or frozen order differs")
    if _decode(_read(root / "status.json")) != source["run"]:
        raise ValueError("TPE retry source requires its closed status replica")
    names = ("tpe-root-failure-completion", "tpe-failure-completion", "tpe-delivery-failure-completion")
    found = [root / name for name in names if os.path.lexists(root / name)]
    if len(found) != 1:
        raise ValueError("TPE retry requires one supported failed closure; missing-terminal or unused attempts cannot resume")
    directory = found[0]
    if directory.resolve(strict=True) != directory:
        raise ValueError("TPE closure path redirected")
    entry = _decode(_read(directory / "entry.json"))
    keys = {"version", "run_id", "before_run", "evidence", "order_sha256", "status_before_sha256", "finished_at", "error"}
    if (not isinstance(entry, dict) or set(entry) != keys or entry["version"] != "tpe-failure-completion-v1"
            or entry["run_id"] != root.name or not isinstance(entry["before_run"], dict)
            or entry["before_run"].get("status") != "running" or _final(entry) != source["run"]
            or entry["order_sha256"] != _digest(source["order"])
            or not isinstance(entry["evidence"], dict) or entry["evidence"].get("phase") != "failed"
            or _read(directory / "run.json") != _bytes(source["run"])):
        raise ValueError("TPE failed closure binding invalid")
    original = authorities[:-1] + ({"order": source["order"], "run": entry["before_run"]},)
    if entry["evidence"].get("authority_sha256") != _digest(original):
        raise ValueError("TPE failed closure ancestry differs")


def submit_retry(manager, source_id, *, idempotency_key, reason="", allowed_roots=None):
    """Register one clean child; not a numerical recovery certificate."""
    if (not isinstance(idempotency_key, str) or not idempotency_key.strip() or len(idempotency_key) > 128
            or not isinstance(reason, str) or len(reason) > 500):
        raise ValueError("TPE retry requires bounded reason and nonblank idempotency key")
    with manager._retry_lock:
        source = manager._orders.get_run_with_order(source_id)
        if not source:
            raise KeyError(source_id)
        run, order = source["run"], source["order"]
        if run.get("status") != "failed" or run.get("internal_execution_contract") != CONTRACT:
            raise ValueError("TPE retry requires its actual failed source")
        configuration = preview(manager, order)
        compiled = prepare_tpe_order(order, manager.jobs_dir, "tpe-preview")
        checksum = compiled["context"].inputs["training_data"].checksum
        if not isinstance(checksum, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", checksum):
            raise ValueError("TPE retry requires the frozen canonical data checksum")
        authorities = capture_delivery_authorities(manager._orders, source)
        job_id = "retry-" + hashlib.sha256((source_id + "\0" + idempotency_key).encode()).hexdigest()[:20]
        existing = manager._orders.get_run(job_id)
        if existing is None:
            _closed_source(manager, source, authorities)
            if os.path.lexists(manager.jobs_dir / job_id):
                raise OrderConflictError("TPE retry workspace exists without child authority")
            if allowed_roots is not None:
                from dsnnml.service.tpe_data_preview import inspect_isolated

                observed = inspect_isolated(manager, order, allowed_roots=allowed_roots)
                if (observed.get("data_validation") != "observed_valid"
                        or observed.get("dataset_sha256") != checksum[7:]
                        or observed.get("order_fingerprint") != configuration["order_fingerprint"]
                        or observed.get("dispatch_authorized") is not False):
                    raise ValueError("TPE retry data observation differs from frozen source order")
        lineage = {"source_job_id": source_id, "root_job_id": run["root_job_id"], "attempt": run["attempt"] + 1,
                   "retry_reason": reason, "retry_idempotency_key": idempotency_key,
                   "retry_request_fingerprint": _fingerprint({"source_job_id": source_id, "reason": reason})}
        proposed = manager._new_submission_info(device="cpu", job_id=job_id, delivery_options={},
                                               production_order=order, lineage=lineage)
        proposed["internal_execution_contract"] = CONTRACT
        child, replayed = manager._orders.reserve_retry(source=source, initial_run=proposed,
                                                       authority_observations=authorities[:-1])
        if replayed:
            return child, True
        return manager._enqueue_run(child, order, reserved=True), False
