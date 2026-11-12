"""Vector retry registration: observe closed evidence, reserve, never dispatch."""

import hashlib
import os
import re

from dsnnml.service.order_repository import OrderConflictError, _fingerprint
from dsnnml.service.tpe_admission import preview_multi
from dsnnml.service.tpe_attempt_evidence import _seconds
from dsnnml.service.tpe_cnn_execution import _Deadline
from dsnnml.service.tpe_completion import inspect_closed_multi_finalization_failure
from dsnnml.service.tpe_data_access import authorize_order_data, normalize_data_roots
from dsnnml.service.tpe_data_preview import inspect_isolated
from dsnnml.service.tpe_delivery_audit import audit_scope
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_delivery_failure import inspect_multi_delivery_failure
from dsnnml.service.tpe_failure import (
    inspect_multi_root_training_failure,
    inspect_multi_training_retry_failure,
)
from dsnnml.service.tpe_order_contract import MULTI_CONTRACT, prepare_multi_tpe_order


def _inspect_source(manager, source, token):
    # Only this pre-registration proof observation is translated. A missing
    # source artifact is invalid evidence, not an uncertain committed request;
    # filesystem/queue failures after registration must still remain failures.
    try:
        return _read_source_evidence(manager, source, token)
    except FileNotFoundError as error:
        raise ValueError("vector retry source evidence is missing") from error


def _read_source_evidence(manager, source, token):
    run = source["run"]
    if "tpe_completion" in run:
        raise ValueError("vector retry registration requires a supported failed closure")
    if "tpe_finalization" in run:
        # This is the latest bill even when the earlier publication succeeded.
        return inspect_closed_multi_finalization_failure(manager._orders, manager.jobs_dir, run["job_id"],
                                                         cancellation_token=token)
    if any(key in run for key in ("tpe_delivery_recovery", "tpe_export_settlement", "tpe_publication",
                                   "tpe_publication_settlement")):
        return inspect_multi_delivery_failure(manager._orders, manager.jobs_dir, run["job_id"],
                                              closed=True, cancellation_token=token)
    if run["attempt"] > 1:
        return inspect_multi_training_retry_failure(manager._orders, manager.jobs_dir, run["job_id"],
                                                    closed=True, cancellation_token=token)
    if run["attempt"] != 1 or any(key.startswith("tpe_") for key in run):
        raise ValueError("vector retry registration requires a supported closed training failure")
    mode = "failed" if os.path.lexists(manager.jobs_dir / run["job_id"] / "tpe/attempt-terminal.json") else "interrupted"
    return inspect_multi_root_training_failure(manager._orders, manager.jobs_dir, run["job_id"],
                                               mode=mode, closed=True, cancellation_token=token)


def register_multi_retry(manager, source_id, *, idempotency_key, allowed_roots, reason=""):
    """Reserve one pending child of an actually closed failed vector source.

    The cooperative 45-second admission observation is outside execution credit.
    It grants neither numerical checkpoint validity nor replay epoch credit: the
    existing owned queue/planner must reverify both before execution. Replay only
    returns the original registration; it does not reread data or enqueue work.
    """
    if (not isinstance(idempotency_key, str) or not idempotency_key.strip() or len(idempotency_key) > 128
            or not isinstance(reason, str) or len(reason) > 500):
        raise ValueError("vector retry requires bounded reason and nonblank idempotency key")
    roots = normalize_data_roots(allowed_roots)
    if not roots:
        raise ValueError("vector retry requires operator-approved data directories")
    with manager._retry_lock:
        source = manager._orders.get_run_with_order(source_id)
        if source is None:
            raise KeyError(source_id)
        run, order = source["run"], source["order"]
        if (run.get("status") != "failed" or run.get("internal_execution_contract") != MULTI_CONTRACT
                or type(run.get("attempt")) is not int or run["attempt"] < 1):
            raise ValueError("vector retry requires its actual failed source")
        authorities = capture_delivery_authorities(manager._orders, source, _contract=MULTI_CONTRACT)
        job_id = "retry-" + hashlib.sha256((source_id + "\0" + idempotency_key).encode()).hexdigest()[:20]
        lineage = dict(source_job_id=source_id, root_job_id=run["root_job_id"], attempt=run["attempt"] + 1,
                       retry_reason=reason, retry_idempotency_key=idempotency_key,
                       retry_request_fingerprint=_fingerprint({"source_job_id": source_id, "reason": reason}))
        proposed = manager._new_submission_info(device="cpu", job_id=job_id, delivery_options={},
                                               production_order=order, lineage=lineage)
        proposed["internal_execution_contract"] = MULTI_CONTRACT
        if manager._orders.get_run(job_id) is None:
            deadline = _Deadline(45, None)
            if os.path.lexists(manager.jobs_dir / job_id):
                raise OrderConflictError("vector retry workspace exists without child authority")

            @audit_scope
            def observe():
                report = preview_multi(manager, order)
                deadline.raise_if_requested("multi_admission_after_configuration")
                compiled = prepare_multi_tpe_order(order, manager.jobs_dir, "tpe-preview")
                checksum = compiled["context"].inputs["training_data"].checksum
                if not isinstance(checksum, str) or not re.fullmatch(r"sha256:[0-9a-f]{64}", checksum):
                    raise ValueError("vector retry requires frozen canonical data checksum")
                # Historical evidence readers also hash/read the dataset. Check
                # current operator scope before those readers, not only inside
                # the later isolated data observer (which checks again).
                authorize_order_data(order, roots)
                closed = _inspect_source(manager, source, deadline)
                remaining = closed.get("remaining_seconds")
                if not _seconds(remaining) or remaining <= 0:
                    raise ValueError("vector retry requires remaining source budget")
                deadline.raise_if_requested("multi_admission_before_data")
                observed = inspect_isolated(manager, order, allowed_roots=roots, _multi=True,
                    timeout_seconds=min(30., deadline.seconds - deadline.elapsed()))
                if (observed.get("contract") != MULTI_CONTRACT or observed.get("data_validation") != "observed_valid"
                        or observed.get("dataset_sha256") != checksum[7:]
                        or observed.get("order_fingerprint") != report["order_fingerprint"]
                        or observed.get("dispatch_authorized") is not False):
                    raise ValueError("vector retry data observation differs from frozen source")
                if _inspect_source(manager, source, deadline) != closed:
                    raise ValueError("vector retry source changed during data observation")

            observe()
            # No read-cache scope crosses the SQLite authority comparison.
            deadline.raise_if_requested("multi_admission_before_registration")
        return manager._orders.reserve_retry(source=source, initial_run=proposed,
                                             authority_observations=authorities[:-1])
