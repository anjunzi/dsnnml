"""Read-only failed-lineage evidence, not checkpoint validation or retry admission.

Keep the original control request and cumulative ledger together. A failed Run
alone cannot prove the old worker stopped. This first seam deliberately does
not deserialize checkpoints, reserve a new attempt or grant training readiness.
"""

import hashlib
from copy import deepcopy

from dsnnml.service.cnn_control_authority import reconstruct_failed_control_attempt
from dsnnml.service.cnn_control_budget import FIELD, _digest, _identity, _validate
from dsnnml.service.cnn_control_budget_exit import read_control_budget_exit
from dsnnml.service.cnn_control_config import inspect_configured_order_control
from dsnnml.service.cnn_control_plan import read_control_plan
from dsnnml.service.order_repository import ProductionOrderRepository


def inspect_failed_control_source(repository, run_id, config):
    """Observe a fully settled failed lineage; recheck before any later action.

    Remaining time stays in integer milliseconds; no upward rounding, refund,
    automatic stale-owner release or inference that a checkpoint is usable.
    Checkpoint numerical inspection and actual retry admission remain separate.
    """
    _identity(ProductionOrderRepository, run_id)
    jobs_root = repository.db_path.parent

    def observe():
        record = deepcopy(repository.get_run_with_order(run_id))
        if record is None:
            raise ValueError("control recovery source missing")
        run, order = record["run"], record["order"]
        planned = inspect_configured_order_control(order, device=run.get("device"), config=config)
        if planned is None:
            raise ValueError("control recovery source has no frozen control")
        authority = reconstruct_failed_control_attempt(repository, jobs_root, run_id, planned.plan)
        request_sha = hashlib.sha256(authority["request"].to_json().encode("utf-8")).hexdigest()
        records, identifier = [], run_id
        while identifier:
            if len(records) >= 32 or identifier in {item["run"]["job_id"] for item in records}:
                raise ValueError("control recovery lineage exceeds bounds")
            item = deepcopy(repository.get_run_with_order(identifier))
            if item is None:
                raise ValueError("control recovery ancestor missing")
            records.append(item)
            identifier = item["run"].get("source_job_id")
        origin = run["root_job_id"]
        if records[-1]["run"]["job_id"] != origin:
            raise ValueError("control recovery root differs")
        binding = {"root_run_id": origin, "budget_id": read_control_plan(planned.plan)["budget_id"],
            "plan_sha256": planned.plan.sha256, "order_sha256": _digest(order),
            "total_ms": planned.budget_seconds * 1000}
        ledger = records[-1]["run"].get(FIELD)
        _validate(ledger, binding)
        operations = {op["attempt_run_id"]: op for op in ledger["operations"].values()}
        if ledger["active"] is not None or set(operations) != {item["run"]["job_id"] for item in records}:
            raise ValueError("control recovery requires a fully settled lineage without other branches")
        receipts = {}
        for item in records:
            identifier = item["run"]["job_id"]
            operation = operations[identifier]
            original = reconstruct_failed_control_attempt(repository, jobs_root, identifier, planned.plan)
            digest = hashlib.sha256(original["request"].to_json().encode("utf-8")).hexdigest()
            if operation["state"] != "settled" or operation["request_sha256"] != digest:
                raise ValueError("control recovery stopped request differs")
            evidence = read_control_budget_exit(jobs_root, binding, operation)
            if any(operation[key] != evidence[key] for key in ("receipt_sha256", "charged_ms")):
                raise ValueError("control recovery settled receipt differs")
            receipts[identifier] = evidence["receipt_sha256"]
            original["recheck"]()
        authority["recheck"]()
        if record != records[0] or any(repository.get_run_with_order(item["run"]["job_id"]) != item for item in records):
            raise ValueError("control recovery source changed during inspection")
        return {"source_run_id": run_id, "source_record_sha256": _digest(record),
            "root_run_id": origin, "lineage_sha256": _digest(records),
            "plan_sha256": planned.plan.sha256, "request_sha256": request_sha,
            "receipt_sha256": receipts[run_id], "charged_ms": ledger["charged_ms"],
            "remaining_ms": max(0, binding["total_ms"] - ledger["charged_ms"]),
            "checkpoint_verified": False, "training_ready": False}

    initial = observe()

    def recheck():
        if observe() != initial:
            raise ValueError("control recovery source changed after inspection")

    return {"evidence": deepcopy(initial), "recheck": recheck}
