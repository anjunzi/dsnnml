"""Internal POD launch journal in existing Run authority; not retry permission.

Persist intent before spawning and bind identities before releasing either gate.
Only the owning service/Run process writes. Child connections never initialize a
database. Missing intent, partial files and interrupted commits remain distinct;
none are evidence that an unobserved process has stopped.
"""

import hashlib
import json
import os
import sqlite3
import uuid
from contextlib import closing, contextmanager
from pathlib import Path

from dsnnml.service.order_repository import ProductionOrderRepository, _fingerprint, _json_dump
from dsnnml.service.pod_process_identity import capture_pod_process
from dsnnml.service.pod_process_ownership import record_pod_ownership

FIELD = "pod_launch_authority"
CONTRACT = "pod-launch-authority-v1"


def _component(order):
    nodes = (order.get("recipe_snapshot") or {}).get("nodes", [])
    if len(nodes) == 1 and nodes[0].get("component") in {"PODProjection", "PODIdentification"}:
        return nodes[0]["component"]
    return None


def begin(repository, run_id, order, workspace, mode):
    """Service only: bind an immutable order and this invocation, exactly once."""
    component = _component(order)
    if component is None:
        return None
    if mode not in {"thread", "process"}:
        raise ValueError("invalid POD execution mode")
    workspace = Path(workspace).absolute()
    if workspace.resolve() != workspace or workspace.is_symlink() or not workspace.is_dir():
        raise ValueError("POD launch workspace must be an existing nonredirected directory")
    owner = capture_pod_process(os.getpid())
    value = {"contract": CONTRACT, "nonce": uuid.uuid4().hex, "order_sha256": _fingerprint(order),
             "component": component, "mode": mode, "workspace": str(workspace),
             "owner": owner, "processes": {}, "invocation_returned": False}
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        current = repository._run_with_order(connection, run_id)
        if (current is None or current["order"] != order or current["run"].get("status") != "running"
                or FIELD in current["run"]):
            raise ValueError("POD launch requires an unchanged running Run without prior intent")
        from dsnnml.service.pod_dispatch_authority import acquire_in_transaction
        acquire_in_transaction(current, repository.jobs_dir, owner)
        repository._upsert_run(connection, {**current["run"], FIELD: value})
    return {"db_path": str(repository.db_path.absolute()), "run_id": run_id, "nonce": value["nonce"],
            "order_sha256": value["order_sha256"]}


@contextmanager
def _change(token, role):
    # Internal transport, never accepted as an HTTP request option or reusable
    # authorization. Possession alone is insufficient: check the calling process.
    actor = capture_pod_process(os.getpid())
    path = Path(token["db_path"])
    if not path.is_absolute() or path.resolve() != path or path.is_symlink():
        raise ValueError("POD authority path changed")
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=5)) as connection:
        connection.row_factory = sqlite3.Row
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            current = ProductionOrderRepository._run_with_order(connection, token["run_id"])
            value = current["run"].get(FIELD) if current else None
            if (not isinstance(value, dict) or value.get("contract") != CONTRACT
                    or value.get("nonce") != token["nonce"] or current["order"] is None
                    or value.get("order_sha256") != token["order_sha256"]
                    or _fingerprint(current["order"]) != token["order_sha256"]
                    or current["run"].get("status") not in {"running", "canceling"}
                    or value.get("invocation_returned") is not False):
                raise ValueError("POD launch authority changed or invocation already returned")
            expected_actor = value["owner"]
            if role == "node" and value["mode"] == "process":
                run = value["processes"].get("run", {})
                if run.get("state") != "bound":
                    raise ValueError("POD isolated Run identity is not bound")
                expected_actor = run["process"]
            if actor != expected_actor:
                raise ValueError("POD launch caller is not its owning process")
            yield value
            current["run"][FIELD] = value
            connection.execute("UPDATE training_runs SET status_json = ? WHERE job_id = ?",
                               (_json_dump(current["run"]), token["run_id"]))


def prepare(token, role, *, request_json=None):
    """Commit intent before process.start(); interrupted intent is NOT no-launch."""
    if role not in {"run", "node"}:
        raise ValueError("invalid POD launch role")
    if role == "node" and not isinstance(request_json, str):
        raise ValueError("POD node requires its exact serialized request")
    with _change(token, role) as value:
        if role in value["processes"] or role == "run" and value["mode"] != "process":
            raise ValueError("POD process launch cannot be repeated")
        entry = {"state": "intent"}
        if role == "node":
            request = json.loads(request_json)
            if (request["runtime"]["run_id"] != token["run_id"]
                    or request["envelope"]["component"] != value["component"]):
                raise ValueError("POD node request identity differs from its Run")
            entry["request_sha256"] = hashlib.sha256(request_json.encode("utf-8")).hexdigest()
        value["processes"][role] = entry


def bind(token, role, pid):
    """Capture already-owned gated process; durable binding precedes gate release."""
    if role not in {"run", "node"}:
        raise ValueError("invalid POD launch role")
    with _change(token, role) as value:
        entry = value["processes"].get(role, {})
        if entry.get("state") != "intent":
            raise ValueError("POD process has no pending launch intent")
        process = capture_pod_process(pid)
        if (process["identity"]["scope"] != value["owner"]["identity"]["scope"]
                or pid == os.getpid() or pid == value["owner"]["identity"]["pid"]):
            raise ValueError("POD process identity is outside its owner scope")
        if role == "node":
            owner_pid = value["owner"]["identity"]["pid"]
            if capture_pod_process(owner_pid) != value["owner"]:
                raise ValueError("POD service identity changed")
            run_pid = value["processes"]["run"]["process"]["identity"]["pid"] if value["mode"] == "process" else None
            record = Path(value["workspace"]) / "pod-processes.json"
            receipt = record_pod_ownership(record, run_id=token["run_id"], component=value["component"],
                request_sha256=entry["request_sha256"], owner_pid=owner_pid, node_pid=pid, run_pid=run_pid)
            entry["record"] = {"path": str(record), **receipt}
        entry.update(state="bound", process=process)


def returned(token):
    """Service invocation returned; does NOT claim a child/process tree stopped."""
    with _change(token, "owner") as value:
        value["invocation_returned"] = True


def abort_before_release(token, role, process):
    """Supervisor only, after cleanup and ONLY if it never attempted gate release.

    A missing process handle/PID is insufficient: start() may have interrupted
    after creation. Keep that intent unknown instead of inventing no-launch.
    """
    if role not in {"run", "node"}:
        raise ValueError("invalid POD launch role")
    if process.pid is None or process.is_alive() or process.exitcode is None:
        return
    with _change(token, role) as value:
        entry = value["processes"].get(role, {})
        if entry.get("state") not in {"intent", "bound"}:
            raise ValueError("POD launch has no unfinished intent")
        entry.update(state="aborted_before_release", observed_exitcode=process.exitcode)
