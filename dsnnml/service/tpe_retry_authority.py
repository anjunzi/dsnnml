"""Read-only direct TPE retry lineage and immutable-spec checks, not admission."""

import copy
import json
import os
import re
from pathlib import Path

from dsnnml.service.tpe_attempt_evidence import _read, inspect_tpe_attempt
from dsnnml.service.tpe_cnn_execution import tpe_search_identity
from dsnnml.service.tpe_journal import _object
from dsnnml.service.tpe_order_contract import (
    CONTRACT,
    MULTI_CONTRACT,
    SEEDED_CONTRACT,
    prepare_multi_tpe_order,
    prepare_tpe_order,
)


def _inspect_retry_lineage(repository, jobs_root, source_id, child_id, *, cancellation_token=None, _historical=False,
                           _contract=CONTRACT, _closed_status=None):
    """Shared direct same-order lineage observation, without execution admission."""
    ids = (source_id, child_id)
    if _contract not in {CONTRACT, SEEDED_CONTRACT, MULTI_CONTRACT} or (_historical and _contract == SEEDED_CONTRACT):
        raise ValueError("unsupported TPE lineage contract/mode")
    if type(_historical) is not bool:
        raise ValueError("historical inspection mode must be boolean")
    if _closed_status is not None and (_contract != SEEDED_CONTRACT or _historical
                                      or _closed_status not in {"failed", "canceled"}):
        raise ValueError("closed seeded inspection requires a failed/canceled child")
    if (any(not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", value)
            for value in ids) or source_id == child_id):
        raise ValueError("TPE retry requires distinct safe source/child Run ids")
    root = Path(jobs_root).absolute()
    keys = ("job_id", "order_id", "status", "device", "source_job_id", "root_job_id", "attempt",
            "internal_execution_contract", "delivery_options")

    def check():
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("tpe_retry_authority")

    def observe():
        check()
        records = [copy.deepcopy(repository.get_run_with_order(value)) for value in ids]
        child_phases = {"running", "failed", "canceled", "succeeded"} if _historical else {"running"}
        if _closed_status is not None:
            child_phases = {_closed_status}
        for run_id, record, phases in zip(ids, records, ({"failed"}, child_phases)):
            if not isinstance(record, dict) or not isinstance(record.get("run"), dict) or not isinstance(record.get("order"), dict):
                raise ValueError("TPE retry authority is missing")
            run, order = record["run"], record["order"]
            if (run.get("job_id") != run_id or run.get("status") not in phases or run.get("device") != "cpu"
                    or run.get("internal_execution_contract") != _contract
                    or run.get("order_id") != order.get("order_id")
                    or run.get("delivery_options") != order.get("delivery_options", {})
                    or type(run.get("attempt")) is not int or run["attempt"] < 1
                    or not isinstance(run.get("root_job_id"), str) or not run["root_job_id"]):
                raise ValueError("TPE retry Run differs from its admitted order or lifecycle")
            directory = root / run_id
            if directory.resolve(strict=True) != directory:
                raise ValueError("TPE authority workspace is redirected")
            saved_order = json.loads(_read(directory / "order.json"), object_pairs_hook=_object)
            status_path = directory / "status.json"
            postexport = None
            if (_historical and _contract == CONTRACT and run_id == child_id and run.get("status") == "failed"
                    and os.path.lexists(directory / "tpe-postexport-failure-completion")):
                from dsnnml.service.linux_tpe_postexport import inspect_postexport_closure
                from dsnnml.service.tpe_delivery_authority import (
                    capture_delivery_authorities,
                    check_delivery_authorities,
                )

                # Only the historical child can have its original close still
                # awaiting status replication. Ancestors and new admission keep
                # requiring their actual synchronized status, without fallback.
                authorities = capture_delivery_authorities(repository, record, cancellation_token=cancellation_token)
                if len(authorities) < 2 or authorities[-2] != records[0]:
                    raise ValueError("postexport history changed its direct parent")
                postexport = inspect_postexport_closure(directory, record, authorities, _pending_replica=True)
                status_path = directory / "tpe-postexport-failure-completion/run.json"
            if run.get("status") == "succeeded":
                from dsnnml.service.tpe_completion import (
                    inspect_completion_binding,
                    inspect_multi_completion_binding,
                )

                (inspect_multi_completion_binding if _contract == MULTI_CONTRACT else inspect_completion_binding)(
                    repository, root, run_id, cancellation_token=cancellation_token)
                status_path = directory / "tpe-completion/run.json"
            saved_run = json.loads(_read(status_path), object_pairs_hook=_object)
            if saved_order != order or not isinstance(saved_run, dict) or any(saved_run.get(k) != run.get(k) for k in keys):
                raise ValueError("TPE authority disk replica differs from repository")
            if postexport is not None:
                check_delivery_authorities(repository, authorities, cancellation_token=cancellation_token)
                if inspect_postexport_closure(directory, record, authorities, _pending_replica=True) != postexport:
                    raise ValueError("postexport child lifecycle changed during lineage inspection")
        source, child = records
        if (source["order"] != child["order"] or child["run"].get("source_job_id") != source_id
                or child["run"]["root_job_id"] != source["run"]["root_job_id"]
                or child["run"]["attempt"] != source["run"]["attempt"] + 1):
            raise ValueError("TPE retry is not the direct same-order lineage")
        if source["run"]["attempt"] == 1 and (source["run"]["root_job_id"] != source_id
                                              or source["run"].get("source_job_id")):
            raise ValueError("TPE root source lineage is inconsistent")
        return records

    return observe()


def inspect_tpe_retry_authority(repository, jobs_root, source_id, child_id, *, cancellation_token=None, _historical=False):
    return _inspect_training_authority(repository, jobs_root, source_id, child_id,
        cancellation_token=cancellation_token, _historical=_historical, multi=False)


def inspect_multi_tpe_retry_authority(repository, jobs_root, source_id, child_id, *, cancellation_token=None, _historical=False):
    """Internal vector stopped training evidence; never a retry grant."""
    return _inspect_training_authority(repository, jobs_root, source_id, child_id,
        cancellation_token=cancellation_token, _historical=_historical, multi=True)


def _inspect_training_authority(repository, jobs_root, source_id, child_id, *, cancellation_token, _historical, multi):
    """Inspect failed training only; consumed delivery must use its own accounting."""
    root = Path(jobs_root).absolute()

    def observe():
        records = _inspect_retry_lineage(repository, root, source_id, child_id,
                                         cancellation_token=cancellation_token, _historical=_historical,
                                         _contract=MULTI_CONTRACT if multi else CONTRACT)
        from dsnnml.service.linux_tpe_preexport import completed_training_gap

        if completed_training_gap(records[0]["run"]):
            raise ValueError("completed training requires delivery-only recovery, not training retry")
        if any(key in records[0]["run"] for key in ("tpe_delivery_reservation", "tpe_delivery_recovery")):
            raise ValueError("TPE consumed delivery requires separate delivery recovery accounting")
        if "tpe_delivery_recovery" in records[1]["run"]:
            raise ValueError("TPE child is reserved for delivery recovery, not training retry")
        return records

    before = observe()
    prepared = (prepare_multi_tpe_order if multi else prepare_tpe_order)(before[0]["order"], root / source_id, source_id)
    context = prepared["context"]
    context.cancellation_token = cancellation_token
    identity, _ = tpe_search_identity(context, prepared["spec"], prepared["timeout_seconds"],
                                      prepared["max_reserved_epochs"])
    def source_evidence():
        if before[0]["run"]["attempt"] == 1:
            if not multi and os.path.lexists(root / source_id / "tpe-root-interruption-completion"):
                from dsnnml.service.linux_tpe_reconcile import inspect_closed_root_source
                return inspect_closed_root_source(repository, root, source_id, identity,
                                                  cancellation_token=cancellation_token)
            return inspect_tpe_attempt(root / source_id / "tpe", identity, source_id,
                                       cancellation_token=cancellation_token)
        from dsnnml.service.tpe_retry_supervision import (
            inspect_closed_multi_retry_source,
            inspect_closed_retry_source,
        )

        inspector = inspect_closed_multi_retry_source if multi else inspect_closed_retry_source
        return inspector(repository, root / source_id, source_id, identity, cancellation_token=cancellation_token)

    evidence = source_evidence()
    if evidence["phase"] != "failed":
        raise ValueError("TPE failed Run has no matching failed attempt settlement")
    current_identity, _ = tpe_search_identity(context, prepared["spec"], prepared["timeout_seconds"],
                                              prepared["max_reserved_epochs"])
    if current_identity != identity or observe() != before or source_evidence() != evidence:
        raise ValueError("TPE authority or evidence changed during inspection")
    return {**evidence, "authority_status": "verified", "child_run_id": child_id,
            "order_id": before[0]["order"]["order_id"], "order_fingerprint": prepared["order_fingerprint"],
            "pending_checks": ["stopped_worker_ownership", "checkpoint_import_and_numerical_restore",
                               "retry_budget_reservation_and_dispatch_recheck"]}
