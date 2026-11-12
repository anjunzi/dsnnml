"""Persist observed recovery identity, without granting dispatch or budget.

The order repository calls this inside its existing registration transaction.
Filesystem/numerical evidence must be revalidated before eventual execution.
An unknown or terminal sibling is not proof that its worker never started.
"""

import json
import re
from copy import deepcopy

from dsnnml.service.cnn_control_budget import _digest
from dsnnml.service.cnn_control_order import plan_order_control
from dsnnml.service.cnn_control_plan import read_control_plan
from dsnnml.service.order_repository import OrderConflictError

FIELD = "cnn_control_recovery"
_SHA = re.compile(r"[0-9a-f]{64}")


def recovery_claim(records, initial_run, evidence):
    """Build a closed internal claim from complete, matching observations."""
    records, evidence = deepcopy((list(records), evidence))
    if not records or len(records) > 32 or not isinstance(evidence, dict):
        raise ValueError("control retry requires bounded recovery observations")
    source, numerical = evidence.get("source"), evidence.get("numerical")
    if not isinstance(source, dict) or not isinstance(numerical, dict):
        raise ValueError("control retry requires source and numerical evidence")
    current = records[0]
    source_id = current["run"]["job_id"]
    root_id = records[-1]["run"]["job_id"]
    planned = plan_order_control(current["order"], device=current["run"].get("device"))
    if (planned is None or evidence.get("dispatch_authorized") is not False
            or source.get("training_ready") is not False or numerical.get("training_ready") is not False
            or source.get("source_run_id") != source_id or numerical.get("source_run_id") != source_id
            or source.get("root_run_id") != root_id or initial_run.get("root_job_id") != root_id
            or initial_run.get("source_job_id") != source_id
            or source.get("source_record_sha256") != _digest(current)
            or numerical.get("source_record_sha256") != _digest(current)
            or source.get("lineage_sha256") != _digest(records)
            or source.get("plan_sha256") != planned.plan.sha256
            or numerical.get("numerical_status") != "verified"
            or numerical.get("control_stopped") is not False
            or type(source.get("remaining_ms")) is not int
            or not 0 < source["remaining_ms"] <= planned.budget_seconds * 1000):
        raise ValueError("control retry evidence differs from authoritative source")
    identifiers = set()
    for index, record in enumerate(records):
        run = record["run"]
        identifier = run["job_id"]
        parent = records[index + 1]["run"]["job_id"] if index + 1 < len(records) else None
        if (identifier in identifiers or run.get("status") != "failed"
                or run.get("root_job_id") != root_id
                or (run.get("source_job_id") not in (None, "") if parent is None else run.get("source_job_id") != parent)
                or type(run.get("attempt")) is not int or run["attempt"] != len(records) - index
                or record["order"] != current["order"] or run.get("device") != "cpu"):
            raise ValueError("control retry evidence lineage differs")
        identifiers.add(identifier)
    completed, total = numerical.get("completed_epoch"), numerical.get("total_epochs")
    if (type(completed) is not int or type(total) is not int or not 1 <= completed <= total
            or total != read_control_plan(planned.plan)["initial"]["epochs"]
            or any(not isinstance(numerical.get(key), str) or _SHA.fullmatch(numerical[key]) is None
                   for key in ("checkpoint_sha256", "manifest_sha256"))):
        raise ValueError("control retry numerical identity invalid")
    mode = "delivery_only" if completed == total else "resume_training"
    if evidence.get("recovery_mode") != mode:
        raise ValueError("control retry mode differs from numerical progress")
    return {"schema_version": "1.0", "attempt_run_id": initial_run["job_id"],
        "source_run_id": source_id, "root_run_id": root_id, "source": source,
        "checkpoint_sha256": numerical["checkpoint_sha256"], "manifest_sha256": numerical["manifest_sha256"],
        "completed_epoch": completed, "total_epochs": total, "recovery_mode": mode,
        "dispatch_authorized": False}


def require_unbranched_order(connection, records):
    """Ignore only terminal siblings whose unused budget permission was closed."""
    from dsnnml.service.cnn_control_dispatch_gate import is_closed_unreserved

    identifiers = {record["run"]["job_id"] for record in records}
    rows = connection.execute("SELECT job_id, status_json FROM training_runs WHERE order_id = ?",
                              (records[0]["order"]["order_id"],)).fetchall()
    for row in rows:
        if row["job_id"] in identifiers:
            continue
        run = json.loads(row["status_json"])
        if run.get("job_id") != row["job_id"] or not is_closed_unreserved(run, records[-1]):
            raise OrderConflictError("control recovery order already has another registered attempt")
