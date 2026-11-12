"""Durable start-vs-abandon gate for reserved search retries, no time expiry."""

from dsnnml.service.anomaly_preview_budget import EXECUTION_FIELD, FIELD
from dsnnml.service.order_repository import OrderConflictError

DISPATCH_FIELD = "anomaly_search_dispatch"


def reconcile_unstarted(repository, observed, *, finished_at):
    """Retire an orphan only while its durable process permission is unused.

    Compare the complete observed Run inside the transaction. This is not a
    claim that a previous host died: even a late worker cannot start after the
    gate closes. Consumed permissions require separate supervision evidence.
    """
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        record = repository._run_with_order(connection, observed["job_id"])
        if record is None or record["run"] != observed:
            return None
        run = record["run"]
        claim, gate = run.get("anomaly_search_recovery"), run.get(DISPATCH_FIELD)
        if (not isinstance(claim, dict) or not isinstance(gate, dict)
                or gate.get("schema_version") != "1.0"
                or gate.get("state") not in {"pending", "started"}
                or run.get("status") not in {"pending", "running", "canceling"}):
            return None
        root_record = repository._run_with_order(connection, claim.get("root_run_id"))
        root = root_record["run"] if root_record else {}
        if root.get(EXECUTION_FIELD) != claim or root.get(FIELD) != claim.get("preview_budget"):
            return None
        root[EXECUTION_FIELD] = None
        run[DISPATCH_FIELD] = dict(schema_version="1.0", state="closed_before_node", reason="service_restart")
        run.update(status="failed", finished_at=finished_at,
                   error="服务重启协调：已原子关闭未使用的节点启动许可，保留预检预算。")
        repository._upsert_run(connection, root)
        repository._upsert_run(connection, run)
        return run


def transition_node_start(repository, run_id, *, start):
    """Claim the process-start permission or permanently close an unclaimed one.

    A node_started gate is never released here, even if process.start later
    fails. Unknown process ownership requires supervisor evidence.
    """
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        record = repository._run_with_order(connection, run_id)
        if record is None:
            raise OrderConflictError("search node Run missing")
        run = record["run"]
        claim = run.get("anomaly_search_recovery")
        if claim is None:
            return False
        gate = run.get(DISPATCH_FIELD)
        if not isinstance(gate, dict) or gate.get("schema_version") != "1.0":
            raise OrderConflictError("search node dispatch gate missing")
        if gate.get("state") not in {"pending", "started"}:
            return False
        if run.get("status") not in ({"running"} if start else {"running", "canceling"}):
            raise OrderConflictError("search node Run cannot transition")
        root = repository._run_with_order(connection, claim["root_run_id"])["run"]
        if root.get(EXECUTION_FIELD) != claim or root.get(FIELD) != claim["preview_budget"]:
            raise OrderConflictError("search node owner changed")
        run[DISPATCH_FIELD] = dict(schema_version="1.0", state="node_started" if start else "closed_before_node")
        if not start:
            root[EXECUTION_FIELD] = None
            repository._upsert_run(connection, root)
        repository._upsert_run(connection, run)
        return True


def transition_dispatch(repository, run_id, *, start, reason=""):
    """Atomically win start or prove this Run can never start through its gate.

    False means another transition won. A started Run is never released here;
    it requires owned-worker exit evidence. Ordinary Runs are unaffected.
    """
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        record = repository._run_with_order(connection, run_id)
        if record is None:
            raise OrderConflictError("search dispatch Run missing")
        run = record["run"]
        claim = run.get("anomaly_search_recovery")
        if claim is None:
            return True
        gate = run.get(DISPATCH_FIELD)
        if not isinstance(gate, dict) or gate.get("schema_version") != "1.0":
            raise OrderConflictError("search dispatch gate missing")
        if gate.get("state") != "pending":
            return False
        root_record = repository._run_with_order(connection, claim["root_run_id"])
        root = root_record["run"] if root_record else {}
        if root.get(EXECUTION_FIELD) != claim or root.get(FIELD) != claim["preview_budget"]:
            raise OrderConflictError("search dispatch owner changed")
        if start:
            if run.get("status") != "pending":
                raise OrderConflictError("search dispatch Run is no longer pending")
            run[DISPATCH_FIELD] = dict(schema_version="1.0", state="started")
        else:
            if reason not in {"queue_rejected", "queued_cancellation", "canceled_before_start"}:
                raise ValueError("invalid unstarted search dispatch reason")
            run[DISPATCH_FIELD] = dict(schema_version="1.0", state="closed_without_start", reason=reason)
            root[EXECUTION_FIELD] = None
            repository._upsert_run(connection, root)
        repository._upsert_run(connection, run)
        return True
