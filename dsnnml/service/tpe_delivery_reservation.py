"""Single-use selected-delivery preparation, not export or publication."""

import copy
import os
from pathlib import Path

from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_attempt_evidence import _decode, _read, inspect_tpe_attempt
from dsnnml.service.tpe_cnn_execution import _Deadline, tpe_search_identity
from dsnnml.service.tpe_delivery_authority import capture_delivery_authorities
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)
from dsnnml.service.tpe_selection import inspect_tpe_multi_selection, inspect_tpe_selection

FIELD = "tpe_delivery_reservation"


def _delivery_source(repository, root, run_id, token, *, _historical=False, _multi=False):
    from dsnnml.service.node_runner import NodeExecutionRequest
    from dsnnml.service.tpe_retry_supervision import (
        inspect_multi_retry_settlement,
        inspect_retry_settlement,
        load_multi_retry_prepared,
        load_retry_prepared,
    )
    from dsnnml.service.tpe_supervision import inspect_multi_tpe_stopped, inspect_tpe_stopped

    if type(_historical) is not bool:
        raise ValueError("delivery historical inspection mode must be boolean")
    before = repository.get_run_with_order(run_id)
    if not isinstance(before, dict):
        raise ValueError("TPE delivery Run is missing")
    run, order = before["run"], before["order"]
    phases = {"running", "failed", "canceled", "succeeded"} if _historical else {"running"}
    if (run.get("status") not in phases or run.get("device") != "cpu"
            or run.get("internal_execution_contract") != (MULTI_CONTRACT if _multi else CONTRACT)
            or run.get("order_id") != order.get("order_id")
            or type(run.get("attempt")) is not int or run["attempt"] < 1):
        raise ValueError("TPE delivery requires its admitted running CPU Run")
    root = Path(root).absolute() / run_id
    if root.resolve(strict=True) != root:
        raise ValueError("TPE delivery workspace is redirected")
    status_path = root / "status.json"
    postexport = None
    if (_historical and not _multi and run.get("status") == "failed"
            and os.path.lexists(root / "tpe-postexport-failure-completion")):
        from dsnnml.service.linux_tpe_postexport import inspect_postexport_closure

        # Use only the exact actual committed snapshot, with the current status
        # either already equal or still byte-bound to its original close intent.
        # This structural binding does not skip any training/ancestor proof below.
        authorities = capture_delivery_authorities(repository, before, cancellation_token=token)
        postexport = inspect_postexport_closure(root, before, authorities, _pending_replica=True)
        status_path = root / "tpe-postexport-failure-completion/run.json"
    if run.get("status") == "succeeded":
        from dsnnml.service.tpe_completion import (
            inspect_completion_binding,
            inspect_multi_completion_binding,
        )

        binding_reader = inspect_multi_completion_binding if _multi else inspect_completion_binding
        binding_reader(repository, root.parent, run_id, cancellation_token=token)
        status_path = root / "tpe-completion/run.json"
    saved_order, saved_status = _read(root / "order.json"), _read(status_path)
    status = _decode(saved_status)
    keys = ("job_id", "order_id", "status", "device", "source_job_id", "root_job_id", "attempt",
            "internal_execution_contract", "delivery_options")
    if (_decode(saved_order) != order or not isinstance(status, dict)
            or any(status.get(key) != run.get(key) for key in keys)
            or run.get("delivery_options") != order.get("delivery_options", {})):
        raise ValueError("TPE delivery order/status replica differs")
    compiler = prepare_multi_tpe_order if _multi else prepare_tpe_order
    spec = compiler(order, root, run_id)
    context = spec["context"]
    context.cancellation_token = token
    identity, _ = tpe_search_identity(context, spec["spec"], spec["timeout_seconds"], spec["max_reserved_epochs"])
    request = NodeExecutionRequest(f"{run_id}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    if run["attempt"] == 1:
        if run.get("root_job_id") != run_id or run.get("source_job_id") not in (None, ""):
            raise ValueError("TPE delivery root lineage differs")
        evidence = inspect_tpe_attempt(root / "tpe", identity, run_id, cancellation_token=token)
        stopped = (inspect_multi_tpe_stopped if _multi else inspect_tpe_stopped)(request, order)
        upper = stopped["elapsed_seconds_upper_bound"]
        if stopped["exitcode"] != 0 or stopped["timed_out"] or upper < evidence["charged_seconds"]:
            raise ValueError("TPE delivery source lacks a completed stopped worker")
        evidence = {**evidence, "charged_seconds": upper,
                    "remaining_seconds": max(0., spec["timeout_seconds"] - upper),
                    "stopped_receipt_sha256": stopped["receipt_sha256"]}
    else:
        prepared = (load_multi_retry_prepared if _multi else load_retry_prepared)(repository, request, order)
        inspector = inspect_multi_retry_settlement if _multi else inspect_retry_settlement
        evidence = inspector(repository, request, order, prepared, cancellation_token=token)
        if run.get("tpe_supervised_settlement") != {**evidence, "settlement_performed": True}:
            raise ValueError("TPE delivery requires persisted supervisor settlement")
    if evidence["phase"] != "trials_completed" or evidence["identity"] != identity:
        raise ValueError("TPE delivery requires completed trials under current identity")
    if (repository.get_run_with_order(run_id) != before or _read(root / "order.json") != saved_order
            or _read(status_path) != saved_status):
        raise ValueError("TPE delivery authority changed")
    if postexport is not None:
        from dsnnml.service.tpe_delivery_authority import check_delivery_authorities

        check_delivery_authorities(repository, authorities, cancellation_token=token)
        if inspect_postexport_closure(root, before, authorities, _pending_replica=True) != postexport:
            raise ValueError("postexport source closure changed during training inspection")
    return spec, evidence


def _multi_delivery_source(repository, root, run_id, token, *, _historical=False):
    return _delivery_source(repository, root, run_id, token, _historical=_historical, _multi=True)


def reserve_tpe_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Consume verification once, pin selection, and charge its entire elapsed time.

    Accepts a trusted existing repository, never a caller-provided approval.
    Crash/failed verification remains consumed. Reserved state must be separately
    claimed and revalidated by a future export worker; no files are exported here.
    """
    return _reserve_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token, multi=False)


def reserve_multi_tpe_delivery(repository, jobs_root, run_id, *, cancellation_token=None):
    """Internal completed-vector selection reservation, not public admission."""
    return _reserve_delivery(repository, jobs_root, run_id, cancellation_token=cancellation_token, multi=True)


def _reserve_delivery(repository, jobs_root, run_id, *, cancellation_token, multi):
    contract = MULTI_CONTRACT if multi else CONTRACT
    source_reader = _multi_delivery_source if multi else _delivery_source
    selector = inspect_tpe_multi_selection if multi else inspect_tpe_selection
    token = _Deadline(3600, cancellation_token)
    before = copy.deepcopy(repository.get_run_with_order(run_id))
    if (not isinstance(before, dict) or before["run"].get("status") != "running"
            or before["run"].get("internal_execution_contract") != contract):
        raise ValueError("TPE delivery reservation requires a running admitted Run")
    authorities = capture_delivery_authorities(repository, before, cancellation_token=cancellation_token,
                                               _contract=contract)
    claim = {"version": "tpe-delivery-reservation-v1", "phase": "verifying", "run_id": run_id,
             "delivery_authorized": False}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        repository._assert_authority(connection, authorities)
        if FIELD in before["run"]:
            raise OrderConflictError("TPE delivery opportunity already consumed")
        claimed = {**before, "run": {**before["run"], FIELD: claim}}
        repository._upsert_run(connection, claimed["run"])
        token.raise_if_requested("tpe_before_delivery_claim_commit")
    authorities = (*authorities[:-1], claimed)

    def settle(value):
        with repository._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            repository._assert_authority(connection, authorities)
            repository._upsert_run(connection, {**claimed["run"], FIELD: value})
            token.raise_if_requested("tpe_before_delivery_settlement_commit")

    try:
        spec, evidence = source_reader(repository, jobs_root, run_id, token)
        token.seconds = evidence["remaining_seconds"]
        token.raise_if_requested("tpe_delivery_verification_budget")
        selection = selector(spec["context"], spec["spec"],
            expected_journal_sha256=evidence["journal_sha256"], timeout_seconds=spec["timeout_seconds"],
            max_reserved_epochs=spec["max_reserved_epochs"])
        if source_reader(repository, jobs_root, run_id, token)[1] != evidence:
            raise ValueError("TPE delivery source changed during selection")
        token.raise_if_requested("tpe_before_delivery_reservation_commit")
        elapsed = token.elapsed()
        if elapsed >= evidence["remaining_seconds"]:
            raise TimeoutError("TPE delivery verification exhausted remaining budget")
        result = {**claim, "phase": "reserved", "source": evidence, "selection": selection,
                  "verification_elapsed_seconds": elapsed,
                  "charged_seconds": evidence["charged_seconds"] + elapsed,
                  "remaining_seconds": evidence["remaining_seconds"] - elapsed,
                  "reserved_epochs": evidence["reserved_epochs"]}
        settle(result)
        return result
    except Exception as error:
        try:
            settle({**claim, "phase": "verification_failed", "verification_elapsed_seconds": token.elapsed(),
                    "error_type": type(error).__name__})
        except Exception as settlement_error:
            error.tpe_delivery_settlement_error = str(settlement_error)[:1000]
        raise
