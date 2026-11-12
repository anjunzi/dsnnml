"""Service-owned imported-CNN launch journal and fail-closed stopped lineage.

Not a client receipt or a retrofit for old Runs. Each process is recorded while
gated; incomplete launch intent remains unknown. Reuse only the OS identity
primitive from POD, never its launch/retry authorization contract.
"""

import hashlib
import json
import os
import re
import sqlite3
import uuid
from contextlib import closing, contextmanager
from pathlib import Path

from dsnnml.service.order_repository import ProductionOrderRepository, _fingerprint, _json_dump
from dsnnml.service.pod_process_identity import capture_pod_process, observe_pod_process

FIELD = "onnx_launch_authority"
CONTRACT = "onnx-import-launch-v1"


def applies(order):
    nodes = (order.get("recipe_snapshot") or {}).get("nodes", [])
    return (order.get("initialization_policy") == "import_onnx" and len(nodes) == 1
            and nodes[0].get("component") == "CNNFieldEncoder")


def _binding(run, order):
    return _fingerprint({"order": order, "run": {key: run.get(key) for key in (
        "job_id", "order_id", "source_job_id", "root_job_id", "attempt", "device",
        "execution_mode", "delivery_options")}})


def begin(repository, run_id, order, mode):
    if not applies(order):
        return None
    if mode not in {"thread", "process"}:
        raise ValueError("invalid imported CNN execution mode")
    owner = capture_pod_process(os.getpid())
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        record = repository._run_with_order(connection, run_id)
        if (record is None or record["order"] != order or record["run"].get("status") != "running"
                or FIELD in record["run"] or record["run"].get("execution_mode") != mode):
            raise ValueError("imported CNN invocation is changed or already used")
        value = {"contract": CONTRACT, "nonce": uuid.uuid4().hex,
                 "binding": _binding(record["run"], order), "mode": mode,
                 "owner": owner, "processes": {}, "returned": False}
        repository._upsert_run(connection, {**record["run"], FIELD: value})
    return {"db_path": str(repository.db_path.absolute()), "run_id": run_id,
            "nonce": value["nonce"], "binding": value["binding"]}


@contextmanager
def _change(token, role):
    actor = capture_pod_process(os.getpid())
    path = Path(token["db_path"])
    if not path.is_absolute() or path.resolve() != path or path.is_symlink():
        raise ValueError("imported CNN authority path changed")
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=5)) as connection:
        connection.row_factory = sqlite3.Row
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            record = ProductionOrderRepository._run_with_order(connection, token["run_id"])
            value = record["run"].get(FIELD) if record else None
            if (not isinstance(value, dict) or value.get("contract") != CONTRACT
                    or value.get("nonce") != token["nonce"] or value.get("binding") != token["binding"]
                    or value["binding"] != _binding(record["run"], record["order"])
                    or record["run"].get("status") not in {"running", "canceling"}
                    or value.get("returned") is not False):
                raise ValueError("imported CNN launch authority changed or closed")
            expected = value["owner"]
            if role == "node" and value["mode"] == "process":
                run = value["processes"].get("run", {})
                if run.get("state") != "bound":
                    raise ValueError("isolated imported CNN Run is not bound")
                expected = run["process"]
            if actor != expected:
                raise ValueError("imported CNN launch caller does not own invocation")
            yield value
            record["run"][FIELD] = value
            connection.execute("UPDATE training_runs SET status_json = ? WHERE job_id = ?",
                               (_json_dump(record["run"]), token["run_id"]))


def prepare(token, role, *, request_json=None):
    if role not in {"run", "node"}:
        raise ValueError("invalid imported CNN process role")
    with _change(token, role) as value:
        if role in value["processes"] or role == "run" and value["mode"] != "process":
            raise ValueError("imported CNN launch cannot repeat")
        entry = {"state": "intent"}
        if role == "node":
            request = json.loads(request_json)
            if (request["runtime"]["run_id"] != token["run_id"]
                    or request["envelope"]["component"] != "CNNFieldEncoder"):
                raise ValueError("imported CNN node does not match its Run")
            entry["request_sha256"] = hashlib.sha256(request_json.encode("utf-8")).hexdigest()
        value["processes"][role] = entry


def bind(token, role, pid):
    with _change(token, role) as value:
        entry = value["processes"].get(role, {})
        if entry.get("state") != "intent":
            raise ValueError("imported CNN process has no launch intent")
        process = capture_pod_process(pid)
        if (process["identity"]["scope"] != value["owner"]["identity"]["scope"]
                or pid in {os.getpid(), value["owner"]["identity"]["pid"]}):
            raise ValueError("imported CNN process is outside its owner scope")
        entry.update(state="bound", process=process)


def returned(token):
    with _change(token, "owner") as value:
        value["returned"] = True  # Not itself evidence of child termination.


def _status(process):
    if type(process) is not dict or set(process) != {"identity", "sha256"}:
        raise ValueError("missing process identity")
    status = observe_pod_process(process["identity"], expected_sha256=process["sha256"])["status"]
    if status == "unknown":
        raise ValueError("unknown process scope or identity")
    return status


def require_stopped(repository, run_id, order):
    """Read-only, all ancestors, no credential backfill and no training fallback."""
    if not applies(order):
        return
    from dsnnml.service.job_manager import OnnxRecoveryNotReadyError

    seen = set()
    try:
        while run_id:
            if run_id in seen or len(seen) >= 64:
                raise ValueError("cyclic or excessive imported CNN ancestry")
            seen.add(run_id)
            record = repository.get_run_with_order(run_id)
            if record is None or record["order"] != order or record["run"].get("status") != "failed":
                raise ValueError("imported CNN source authority missing or changed")
            run = record["run"]
            value = run.get(FIELD)
            if (type(value) is not dict or set(value) != {
                    "contract", "nonce", "binding", "mode", "owner", "processes", "returned"}
                    or value.get("contract") != CONTRACT or value.get("binding") != _binding(run, order)
                    or not isinstance(value.get("nonce"), str)
                    or re.fullmatch(r"[0-9a-f]{32}", value["nonce"]) is None
                    or value.get("mode") not in {"thread", "process"}
                    or value["mode"] != run.get("execution_mode") or type(value.get("returned")) is not bool):
                raise ValueError("missing or changed imported CNN launch journal")
            if _status(value["owner"]) != "stopped" and not value["returned"]:
                raise ValueError("source invocation may still launch work")
            roles = {"node", "run"} if value["mode"] == "process" else {"node"}
            if type(value["processes"]) is not dict or set(value["processes"]) != roles:
                raise ValueError("source launch journal incomplete")
            for role, entry in value["processes"].items():
                keys = {"state", "process", "request_sha256"} if role == "node" else {"state", "process"}
                if type(entry) is not dict or set(entry) != keys or entry.get("state") != "bound":
                    raise ValueError("unresolved launch intent")
                if role == "node" and (not isinstance(entry["request_sha256"], str)
                        or re.fullmatch(r"[0-9a-f]{64}", entry["request_sha256"]) is None):
                    raise ValueError("missing node request binding")
                if _status(entry["process"]) != "stopped":
                    raise ValueError("source process is still running")
            run_id = run.get("source_job_id")
    except (ValueError, KeyError, TypeError, OSError, sqlite3.DatabaseError) as exc:
        raise OnnxRecoveryNotReadyError(
            "导入CNN来源进程停止凭据缺失、未知或未通过校验；拒绝恢复，不补造旧凭据或重新训练。"
        ) from exc
