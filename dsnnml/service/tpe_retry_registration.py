"""TPE same-order branch exclusion inside the existing SQLite transaction.

Registration is not a stopped-worker proof, a budget lease or dispatch authority.
Unknown/terminal siblings are not silently discarded: their execution is unknown.
"""

import json

from dsnnml.service.order_repository import OrderConflictError
from dsnnml.service.tpe_order_contract import CONTRACT, MULTI_CONTRACT, SEEDED_CONTRACT


def require_unbranched_tpe_order(connection, source, initial_run):
    contract = source["run"].get("internal_execution_contract")
    if (contract not in {CONTRACT, SEEDED_CONTRACT, MULTI_CONTRACT}
            or initial_run.get("internal_execution_contract") != contract):
        raise ValueError("TPE retry must retain its internal execution contract")
    rows = connection.execute("SELECT job_id, status_json FROM training_runs WHERE order_id = ?",
                              (source["order"]["order_id"],)).fetchmany(33)
    if len(rows) > 32:
        raise OrderConflictError("TPE retry lineage exceeds its bounded registration scope")
    runs = {row["job_id"]: json.loads(row["status_json"]) for row in rows}
    current = source["run"]["job_id"]
    expected_attempt = source["run"]["attempt"]
    root = source["run"].get("root_job_id")
    seen = set()
    while current:
        run = runs.get(current)
        if (current in seen or not isinstance(run, dict) or run.get("job_id") != current
                or run.get("order_id") != source["order"]["order_id"] or run.get("status") != "failed"
                or run.get("internal_execution_contract") != contract or run.get("device") != "cpu"
                or run.get("delivery_options") != initial_run.get("delivery_options")
                or type(run.get("attempt")) is not int or run["attempt"] != expected_attempt
                or run.get("root_job_id") != root):
            raise OrderConflictError("TPE registered direct ancestry is inconsistent")
        seen.add(current)
        parent = run.get("source_job_id")
        if expected_attempt == 1:
            if parent not in (None, "") or current != root:
                raise OrderConflictError("TPE registered root identity is inconsistent")
            current = None
        else:
            if not isinstance(parent, str) or not parent:
                raise OrderConflictError("TPE registered direct parent is missing")
            current = parent
        expected_attempt -= 1
    if expected_attempt != 0 or set(runs) != seen:
        raise OrderConflictError("TPE order already has another registered attempt; do not branch retries")
