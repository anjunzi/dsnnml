"""Shared, read-only POD retry checks and immutable queued source claims.

This observes only the service-owned local launch protocol, not arbitrary user
process trees. No PID is killed and no numerical algorithm is run here.
"""

import re
import sqlite3
from pathlib import Path

from dsnnml.service.order_repository import _fingerprint
from dsnnml.service.pod_launch_authority import CONTRACT as LAUNCH_CONTRACT
from dsnnml.service.pod_launch_authority import FIELD as LAUNCH_FIELD
from dsnnml.service.pod_launch_authority import _component
from dsnnml.service.pod_process_identity import observe_pod_process
from dsnnml.service.pod_process_ownership import inspect_pod_ownership

FIELD = "pod_retry_claim"
CONTRACT = "pod-retry-claim-v1"
MAX_GENERATIONS = 64


def _observe(entry):
    if type(entry) is not dict or set(entry) != {"identity", "sha256"}:
        raise ValueError("POD process identity missing")
    result = observe_pod_process(entry["identity"], expected_sha256=entry["sha256"])
    if result["status"] == "unknown":
        raise ValueError("POD process ownership is unknown")
    return result["status"]


def _stopped(record, jobs_dir):
    run, order = record["run"], record["order"]
    component = _component(order)
    value = run.get(LAUNCH_FIELD)
    workspace = (Path(jobs_dir) / run["job_id"]).absolute()
    if component is not None and run.get("status") == "failed" and value is None:
        from dsnnml.service.pod_dispatch_authority import is_closed_unlaunched
        if is_closed_unlaunched(record, jobs_dir):
            return
    if (component is None or run.get("status") != "failed" or type(value) is not dict
            or value.get("contract") != LAUNCH_CONTRACT or value.get("component") != component
            or value.get("order_sha256") != _fingerprint(order)
            or not isinstance(value.get("nonce"), str) or not re.fullmatch(r"[0-9a-f]{32}", value["nonce"])
            or value.get("mode") not in {"thread", "process"} or value["mode"] != run.get("execution_mode")
            or value.get("workspace") != str(workspace) or workspace.resolve() != workspace
            or not workspace.is_dir() or type(value.get("invocation_returned")) is not bool):
        raise ValueError("POD launch binding is unavailable or changed")
    owner_state = _observe(value["owner"])
    if not value["invocation_returned"] and owner_state != "stopped":
        raise ValueError("POD unreturned invocation still has a live owner")
    processes = value["processes"]
    if (type(processes) is not dict or set(processes) - {"run", "node"}
            or value["mode"] == "thread" and "run" in processes
            or value["mode"] == "process" and "node" in processes
            and processes.get("run", {}).get("state") != "bound"):
        raise ValueError("POD launch roles differ")
    expected = {"owner": value["owner"]}
    for role, entry in processes.items():
        if type(entry) is not dict or entry.get("state") not in {"bound", "aborted_before_release"}:
            raise ValueError("POD process has unresolved launch intent")
        if entry["state"] == "aborted_before_release":
            if type(entry.get("observed_exitcode")) is not int:
                raise ValueError("POD gated abort is unproven")
        if "process" in entry:
            if _observe(entry["process"]) != "stopped":
                raise ValueError("POD recorded process is still running")
            expected[role] = entry["process"]
        elif entry["state"] == "bound":
            raise ValueError("POD bound process identity is missing")
    node = processes.get("node", {})
    if node.get("state") == "bound":
        reference = node["record"]
        if (reference["path"] != str(workspace / "pod-processes.json") or reference["run_id"] != run["job_id"]
                or reference["component"] != component or reference["request_sha256"] != node["request_sha256"]):
            raise ValueError("POD record binding differs")
        report = inspect_pod_ownership(reference["path"], expected_sha256=reference["sha256"],
            run_id=run["job_id"], component=component, request_sha256=node["request_sha256"],
            owner_must_be_stopped=not value["invocation_returned"], expected_processes=expected)
        if report["status"] != "stopped":
            raise ValueError("POD recorded execution exit is unproven")


def _claim(records, run_id):
    return {"contract": CONTRACT, "run_id": run_id, "source_run_id": records[0]["run"]["job_id"],
            "source_record_sha256": _fingerprint(records[0]),
            "lineage_sha256": _fingerprint({"records": records})}


def _collect(repository, jobs_dir, source_id):
    records, seen = [], set()
    while source_id:
        if source_id in seen or len(records) >= MAX_GENERATIONS:
            raise ValueError("POD recovery lineage is cyclic or exceeds bounds")
        seen.add(source_id)
        record = repository.get_run_with_order(source_id)
        if record is None or record["order"] is None:
            raise ValueError("POD authoritative ancestor missing")
        _stopped(record, jobs_dir)
        records.append(record)
        source_id = record["run"].get("source_job_id")
    root = records[-1]["run"]["job_id"]
    for index, record in enumerate(records):
        run = record["run"]
        if (record["order"] != records[0]["order"] or run.get("root_job_id") != root
                or type(run.get("attempt")) is not int or run["attempt"] != len(records) - index
                or run.get("device") != "cpu" or run.get("delivery_options") != records[0]["run"].get("delivery_options")):
            raise ValueError("POD ancestor lineage or execution options changed")
        if index + 1 < len(records):
            if run.get(FIELD) != _claim(records[index + 1:], run["job_id"]):
                raise ValueError("POD ancestor claim differs from its fixed source")
        elif FIELD in run:
            raise ValueError("POD root must not carry a retry claim")
    return records


def prepare(repository, jobs_dir, source_id, order):
    """Same inspection for preview and submission; reservation rechecks snapshots."""
    if _component(order) is None:
        return None
    from dsnnml.service.job_manager import PODRecoveryNotReadyError
    try:
        records = _collect(repository, jobs_dir, source_id)
        if records[0]["order"] != order:
            raise ValueError("POD retry order changed")
        # Close mixed-read windows without holding SQLite while inspecting files.
        if any(repository.get_run_with_order(r["run"]["job_id"]) != r for r in records):
            raise ValueError("POD authority changed during inspection")
    except (ValueError, OSError, KeyError, TypeError, sqlite3.DatabaseError) as exc:
        raise PODRecoveryNotReadyError(
            "POD来源、逐代启动记录或停止状态未通过检查；未授权新任务执行。缺失或未知证据不能按已停止处理。") from exc

    def recheck():
        current = prepare(repository, jobs_dir, source_id, order)
        if current["records"] != records:
            raise PODRecoveryNotReadyError("POD来源在准备后发生变化；请重新核验，不会沿用旧预检结果。")

    return {"records": records, "recheck": recheck,
            "pod_recovery": {"contract": CONTRACT, "lineage_sha256": _fingerprint({"records": records})}}


def registration_claim(records, initial_run, evidence):
    """Repository-only claim construction, no filesystem access inside transaction."""
    if (evidence != {"contract": CONTRACT, "lineage_sha256": _fingerprint({"records": records})}
            or initial_run.get("source_job_id") != records[0]["run"]["job_id"]):
        raise ValueError("POD recovery observation changed before registration")
    return _claim(records, initial_run["job_id"])


def require_dispatch(repository, jobs_dir, run_id):
    """Recheck fixed ancestors immediately before beginning the new invocation."""
    from dsnnml.service.job_manager import PODRecoveryNotReadyError
    current = repository.get_run_with_order(run_id)
    if current is None or current["order"] is None or _component(current["order"]) is None:
        return
    run = current["run"]
    source_id = run.get("source_job_id")
    if not source_id:
        if FIELD in run:
            raise PODRecoveryNotReadyError("POD初始任务不得携带恢复来源凭据。")
        return
    guard = prepare(repository, jobs_dir, source_id, current["order"])
    if run.get(FIELD) != _claim(guard["records"], run_id) or repository.get_run_with_order(run_id) != current:
        raise PODRecoveryNotReadyError("POD排队任务来源与受理时固定凭据不一致；未进入算法执行。")
