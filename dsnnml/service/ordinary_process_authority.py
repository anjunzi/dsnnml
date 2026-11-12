"""Local CPU/CUDA ordinary execution journal and recorded-process recovery claim.

Reuses OS identity and repository transactions, not another family's authority.
No client evidence, PID discovery, old-Run backfill or arbitrary-tree claim.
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

FIELD = "ordinary_launch_authority"
REQUIRED = "ordinary_launch_required"
CLAIM = "ordinary_retry_claim"
CONTRACT = "ordinary-local-cpu-launch-v1"
CUDA_CONTRACT = "ordinary-local-cuda-launch-v1"
SCOPE = "recorded_processes_only"


def _device_contract(device):
    # Public submission resolves auto/cuda to a canonical indexed device before
    # persisting the Run. Never upgrade old CPU evidence into CUDA authority.
    if device == "cpu":
        return CONTRACT
    if isinstance(device, str) and re.fullmatch(r"cuda:(0|[1-9][0-9]*)", device):
        return CUDA_CONTRACT
    raise ValueError("ordinary authority requires a canonical CPU or CUDA device")


def supported_runner(runner):
    from dsnnml.service.runner import DefaultJobRunner
    return type(runner) is DefaultJobRunner and runner._enable_node_processes


def applies(order):
    from dsnnml.service.restart_stop_fence import uses_dedicated_authority
    return bool(order.get("recipe_snapshot", {}).get("nodes")) and not uses_dedicated_authority(order)


def _binding(run, order):
    fields = {key: run.get(key) for key in (
        "job_id", "order_id", "source_job_id", "root_job_id", "attempt", "device",
        "execution_mode", "delivery_options")}
    if "maintainer_launch" in run:
        fields["maintainer_launch"] = run["maintainer_launch"]
    return _fingerprint({"order": order, "run": fields})


def _status(identity):
    if type(identity) is not dict or set(identity) != {"identity", "sha256"}:
        raise ValueError("process capture missing")
    value = observe_pod_process(identity["identity"], expected_sha256=identity["sha256"])
    if value["status"] == "unknown":
        raise ValueError("process observation unknown")
    return value["status"]


def begin(repository, run_id, order, mode):
    if not applies(order):
        return None
    if mode not in {"thread", "process"}:
        raise ValueError("ordinary launch mode invalid")
    owner = capture_pod_process(os.getpid())
    session = getattr(repository, "maintainer_session", None)
    launch = session.require_active(order) if session else None
    with repository._connect() as connection:
        connection.execute("BEGIN IMMEDIATE")
        record = repository._run_with_order(connection, run_id)
        if (record is None or record["order"] != order or record["run"].get("status") != "running"
                or FIELD in record["run"] or REQUIRED in record["run"]
                or record["run"].get("execution_mode") != mode):
            raise ValueError("ordinary invocation changed or already started")
        if launch is not None:
            record["run"]["maintainer_launch"] = launch
        value = dict(contract=_device_contract(record["run"].get("device")), scope=SCOPE, nonce=uuid.uuid4().hex, binding=_binding(record["run"], order),
                     mode=mode, owner=owner, processes={}, returned=False)
        repository._upsert_run(connection, {**record["run"], FIELD: value, REQUIRED: True})
    return dict(db_path=str(repository.db_path.absolute()), run_id=run_id, nonce=value["nonce"], binding=value["binding"])


@contextmanager
def _change(token, role):
    actor = capture_pod_process(os.getpid())
    path = Path(token["db_path"])
    if not path.is_absolute() or path.resolve() != path or path.is_symlink():
        raise ValueError("ordinary authority path changed")
    with closing(sqlite3.connect(path.as_uri() + "?mode=rw", uri=True, timeout=5)) as connection:
        connection.row_factory = sqlite3.Row
        with connection:
            connection.execute("BEGIN IMMEDIATE")
            record = ProductionOrderRepository._run_with_order(connection, token["run_id"])
            value = record["run"].get(FIELD) if record else None
            if (not isinstance(value, dict) or record["run"].get(REQUIRED) is not True
                    or value.get("contract") != _device_contract(record["run"].get("device")) or value.get("nonce") != token["nonce"]
                    or value.get("binding") != token["binding"] or value["binding"] != _binding(record["run"], record["order"])
                    or record["run"].get("status") not in {"running", "canceling"} or value.get("returned") is not False):
                raise ValueError("ordinary launch authority changed or closed")
            expected = value["owner"]
            if role == "node" and value["mode"] == "process":
                entry = value["processes"].get("run", {})
                if entry.get("state") != "bound":
                    raise ValueError("ordinary isolated Run not bound")
                expected = entry["process"]
            if actor != expected:
                raise ValueError("ordinary launch caller is not its owner")
            yield value, record["order"]
            record["run"][FIELD] = value
            connection.execute("UPDATE training_runs SET status_json=? WHERE job_id=?", (_json_dump(record["run"]), token["run_id"]))


def prepare(token, role, request_json=None):
    if role not in {"run", "node"}:
        raise ValueError("invalid ordinary process role")
    with _change(token, role) as (value, order):
        key, entry = "run", {"state": "intent", "role": role}
        if role == "node":
            request = json.loads(request_json)
            envelope = request["envelope"]
            key = request["request_id"]
            node_id = envelope["node_id"]
            if (request["runtime"]["run_id"] != token["run_id"]
                    or key != f"{token['run_id']}:{envelope['stage_id']}:{node_id}"
                    or not any(n["node_id"] == node_id and n["component"] == envelope["component"]
                               for n in order["recipe_snapshot"]["nodes"])):
                raise ValueError("ordinary node request differs from its Run")
            entry.update(request_sha256=hashlib.sha256(request_json.encode('utf-8')).hexdigest(), node_id=node_id)
        elif value["mode"] != "process":
            raise ValueError("thread invocation cannot launch an isolated Run")
        if key in value["processes"] or len(value["processes"]) >= 65:
            raise ValueError("ordinary launch repeated or excessive")
        value["processes"][key] = entry
        return key


def bind(token, role, key, pid):
    with _change(token, role) as (value, _):
        entry = value["processes"].get(key, {})
        if entry.get("state") != "intent" or entry.get("role") != role:
            raise ValueError("ordinary launch intent unavailable")
        identity = capture_pod_process(pid)
        if (identity["identity"]["scope"] != value["owner"]["identity"]["scope"]
                or pid in {os.getpid(), value["owner"]["identity"]["pid"]}):
            raise ValueError("ordinary child identity differs from owned scope")
        entry.update(state="bound", process=identity)


def stopped(token, role, key, process):
    """Called by the owning supervisor only after join/cleanup, never by child."""
    with _change(token, role) as (value, _):
        entry = value["processes"].get(key, {})
        if (entry.get("state") != "bound" or entry.get("role") != role
                or process.pid != entry["process"]["identity"]["pid"] or process.is_alive()
                or type(process.exitcode) is not int or _status(entry["process"]) != "stopped"):
            raise ValueError("ordinary process stop not proven")
        entry.update(state="stopped", exitcode=process.exitcode)


def untracked(token):
    # Preserve inline/custom routing but do not issue a positive recovery claim.
    with _change(token, "node") as (value, _):
        value["processes"]["untracked"] = {"state": "unknown", "role": "node"}


def returned(token):
    with _change(token, "owner") as (value, _):
        value["returned"] = True  # Invocation return is not child stop evidence.


def _check(record, stop_observer=None):
    status = stop_observer or _status
    run, order = record["run"], record["order"]
    value = run.get(FIELD)
    if (run.get("status") != "failed" or run.get(REQUIRED) is not True
            or type(value) is not dict or set(value) != {"contract", "scope", "nonce", "binding", "mode", "owner", "processes", "returned"}
            or value["contract"] != _device_contract(run.get("device")) or value["scope"] != SCOPE or value["binding"] != _binding(run, order)
            or type(value["nonce"]) is not str or not re.fullmatch('[0-9a-f]{32}', value["nonce"])
            or value["mode"] not in {"thread", "process"} or value["mode"] != run.get("execution_mode")
            or type(value["returned"]) is not bool):
        raise ValueError("ordinary authority missing or changed")
    if status(value["owner"]) != "stopped" and not value["returned"]:
        raise ValueError("ordinary invocation owner still active")
    processes = value["processes"]
    if (type(processes) is not dict or not processes or len(processes) > 65
            or not any(key != "run" for key in processes)
            or value["mode"] == "thread" and "run" in processes):
        raise ValueError("ordinary process inventory invalid")
    identities = {value["owner"]["sha256"]}
    for key, entry in processes.items():
        if type(entry) is not dict or entry.get("state") not in {"bound", "stopped"}:
            raise ValueError("ordinary launch intent unresolved")
        role = "run" if key == "run" else "node"
        expected = {"state", "role", "process"} | ({"node_id", "request_sha256"} if role == "node" else set())
        if entry["state"] == "stopped":
            expected.add("exitcode")
            if type(entry.get("exitcode")) is not int:
                raise ValueError("ordinary stored exit invalid")
        if set(entry) != expected or entry["role"] != role or status(entry["process"]) != "stopped":
            raise ValueError("ordinary recorded process still live or unknown")
        if entry["process"]["identity"]["scope"] != value["owner"]["identity"]["scope"]:
            raise ValueError("ordinary process scope changed")
        if entry["process"]["sha256"] in identities:
            raise ValueError("ordinary process identity repeated")
        identities.add(entry["process"]["sha256"])
        if role == "node":
            if (type(entry["request_sha256"]) is not str or not re.fullmatch('[0-9a-f]{64}', entry["request_sha256"])
                    or not any(n["node_id"] == entry["node_id"] for n in order["recipe_snapshot"]["nodes"])
                    or not key.startswith(run["job_id"] + ":") or not key.endswith(":" + entry["node_id"])
                    or value["mode"] == "process" and "run" not in processes):
                raise ValueError("ordinary node binding incomplete")


def _claim(records, run_id):
    return dict(contract="ordinary-recorded-stop-claim-v1", scope=SCOPE, run_id=run_id,
                source_run_id=records[0]["run"]["job_id"], lineage_sha256=_fingerprint({"records": records}))


def prepare_recovery(repository, source_id, order):
    from dsnnml.service.job_manager import RecoveryStopUnverifiedError
    try:
        records, seen = [], set()
        while source_id:
            if source_id in seen or len(records) >= 64:
                raise ValueError("ordinary lineage cyclic or excessive")
            seen.add(source_id)
            record = repository.get_run_with_order(source_id)
            if record is None or record["order"] != order or not applies(order):
                raise ValueError("ordinary source order missing or changed")
            session = getattr(repository, "maintainer_session", None)
            if "maintainer_launch" in record["run"] and session is None:
                raise ValueError("maintainer-enrolled source requires live host authorization")
            observer = session.stop_observer(record) if session else None
            _check(record, observer)
            records.append(record)
            source_id = record["run"].get("source_job_id")
        root = records[-1]["run"]["job_id"]
        for index, record in enumerate(records):
            run = record["run"]
            if (run.get("root_job_id") != root or type(run.get("attempt")) is not int
                    or run["attempt"] != len(records) - index):
                raise ValueError("ordinary ancestor lineage changed")
            if index + 1 < len(records):
                if run.get(CLAIM) != _claim(records[index + 1:], run["job_id"]):
                    raise ValueError("ordinary ancestor claim changed")
            elif CLAIM in run:
                raise ValueError("ordinary root carries a retry claim")
        if any(repository.get_run_with_order(r["run"]["job_id"]) != r for r in records):
            raise ValueError("ordinary authority changed during observation")
    except (ValueError, OSError, KeyError, TypeError, IndexError, sqlite3.DatabaseError) as exc:
        raise RecoveryStopUnverifiedError("普通训练来源或祖先的持久启动/停止凭据未通过校验；拒绝恢复，不补造旧凭据或重新训练。") from exc

    def recheck():
        if prepare_recovery(repository, records[0]["run"]["job_id"], order)["records"] != records:
            raise RecoveryStopUnverifiedError("普通训练来源在受理前发生变化；停止凭据需要重新核对。")
    return dict(records=records, recheck=recheck, ordinary_recovery={
        "contract": _device_contract(records[0]["run"].get("device")),
        "lineage_sha256": _fingerprint({"records": records})})


def registration_claim(records, initial_run, evidence):
    if (evidence != {"contract": _device_contract(records[0]["run"].get("device")), "lineage_sha256": _fingerprint({"records": records})}
            or initial_run.get("source_job_id") != records[0]["run"]["job_id"]):
        raise ValueError("ordinary registration observation changed")
    return _claim(records, initial_run["job_id"])


def require_dispatch(repository, run_id):
    from dsnnml.service.job_manager import RecoveryStopUnverifiedError
    current = repository.get_run_with_order(run_id)
    if current is None or not current["run"].get("source_job_id"):
        return
    if CLAIM not in current["run"]:
        raise RecoveryStopUnverifiedError("普通训练恢复缺少受理时固定的停止凭据；拒绝执行。")
    guard = prepare_recovery(repository, current["run"]["source_job_id"], current["order"])
    if current["run"][CLAIM] != _claim(guard["records"], run_id) or repository.get_run_with_order(run_id) != current:
        raise RecoveryStopUnverifiedError("普通训练恢复的排队来源凭据已变化；拒绝执行。")
