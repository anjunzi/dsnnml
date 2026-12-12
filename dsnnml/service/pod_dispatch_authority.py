"""Durable POD invocation fence: entering and closing compete in SQLite.

Only a closed, bound gate with no launch journal proves this invocation cannot
start. Missing metadata, queue exceptions and orphan status do not prove that.
"""

import os
from pathlib import Path

from dsnnml.service.order_repository import _fingerprint
from dsnnml.service.pod_launch_authority import FIELD as LAUNCH_FIELD
from dsnnml.service.pod_launch_authority import _component
from dsnnml.service.pod_process_identity import capture_pod_process, observe_pod_process

FIELD = "pod_dispatch_gate"
CONTRACT = "pod-dispatch-gate-v1"
REASONS = {"queue_rejected", "prelaunch_failed", "canceled", "service_restart"}
_RUN_FIELDS = ("job_id", "order_id", "source_job_id", "root_job_id", "attempt", "device",
               "delivery_options", "execution_mode", "pod_retry_claim")


def _binding(run, order):
    fields = {key: run.get(key) for key in _RUN_FIELDS}
    # Preserve the byte identity of existing/local gates without this claim.
    if "s3_projection_stage_claim" in run:
        fields["s3_projection_stage_claim"] = run["s3_projection_stage_claim"]
    if "s3_identification_stage_claim" in run:
        fields["s3_identification_stage_claim"] = run["s3_identification_stage_claim"]
    return _fingerprint({"run": fields, "order": order})


def pending_gate(run, order, jobs_dir):
    """Only admission transactions introduce this service-owned pending gate."""
    if _component(order) is None:
        return None
    return {"contract": CONTRACT, "state": "pending", "binding_sha256": _binding(run, order),
            "jobs_dir": str(Path(jobs_dir).absolute()), "owner": capture_pod_process(os.getpid())}


def _bound(record, jobs_dir):
    run, order = record["run"], record["order"]
    gate = run.get(FIELD)
    expected_keys = {"contract", "state", "binding_sha256", "jobs_dir", "owner"}
    if isinstance(gate, dict) and gate.get("state") == "closed_unlaunched":
        expected_keys.add("reason")
    if (order is None or _component(order) is None or type(gate) is not dict or set(gate) != expected_keys
            or gate.get("contract") != CONTRACT or gate.get("binding_sha256") != _binding(run, order)
            or gate.get("jobs_dir") != str(Path(jobs_dir).absolute())
            or gate.get("state") not in {"pending", "worker_entered", "invoking", "closed_unlaunched"}
            or type(gate.get("owner")) is not dict or set(gate["owner"]) != {"identity", "sha256"}):
        raise ValueError("POD dispatch identity is missing or changed")
    observation = observe_pod_process(gate["owner"]["identity"], expected_sha256=gate["owner"]["sha256"])
    if observation["status"] == "unknown":
        raise ValueError("POD dispatch owner scope is unknown")
    if gate["state"] == "closed_unlaunched" and gate.get("reason") not in REASONS:
        raise ValueError("POD unlaunched closure has an invalid reason")
    return gate


def enter_worker(repository, run_id, *, start, started_at):
    """One worker may claim a pending Run; late/duplicate callbacks do nothing."""
    actor = capture_pod_process(os.getpid())
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        record = repository._run_with_order(connection, run_id)
        if record is None:
            raise ValueError("POD registered Run missing")
        run = record["run"]
        gate = _bound(record, repository.jobs_dir)
        allowed_status = {"pending"} if start else {"pending", "canceling"}
        if gate["state"] != "pending" or run.get("status") not in allowed_status:
            return None
        if actor != gate["owner"] or LAUNCH_FIELD in run:
            raise ValueError("POD worker does not own the unused invocation")
        if start:
            run[FIELD] = {**gate, "state": "worker_entered"}
            run.update(status="running", started_at=started_at)
        else:
            run[FIELD] = {**gate, "state": "closed_unlaunched", "reason": "canceled"}
            run["status"] = "canceling"
        repository._upsert_run(connection, run)
        return run


def acquire_in_transaction(record, jobs_dir, owner):
    """Called in the same transaction that first writes the launch journal."""
    gate = _bound(record, jobs_dir)
    if (gate["state"] != "worker_entered" or gate["owner"] != owner
            or record["run"].get("status") != "running" or LAUNCH_FIELD in record["run"]):
        raise ValueError("POD invocation permission was used or closed")
    record["run"][FIELD] = {**gate, "state": "invoking"}


def close_unlaunched(repository, run_id, *, reason, observed=None):
    """Atomically forbid future invocation, even if a queued callback arrives later.

    A live old owner is not inferred dead: it simply cannot acquire this closed
    permission. The same-database gate is the proof, not worker/PID disappearance.
    """
    if reason not in REASONS:
        raise ValueError("invalid POD dispatch close reason")
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        record = repository._run_with_order(connection, run_id)
        if record is None or record["order"] is None or _component(record["order"]) is None:
            return None
        run = record["run"]
        if observed is not None and run != observed:
            return None
        if FIELD not in run:
            return None  # Never manufacture a gate for historical unknown work.
        gate = _bound(record, repository.jobs_dir)
        if (gate["state"] not in {"pending", "worker_entered"} or LAUNCH_FIELD in run
                or run.get("status") not in {"pending", "running", "canceling", "failed", "canceled"}):
            return None
        run[FIELD] = {**gate, "state": "closed_unlaunched", "reason": reason}
        repository._upsert_run(connection, run)
        return run


def is_closed_unlaunched(record, jobs_dir):
    """Read-only proof of no invocation; not by itself retry authorization."""
    gate = _bound(record, jobs_dir)
    return gate["state"] == "closed_unlaunched" and LAUNCH_FIELD not in record["run"]
