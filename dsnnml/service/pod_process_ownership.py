"""Bound POD process records, not a public retry authorization or tree proof.

Only trusted launch code may create records and store their digest in Run
authority. An absent/partial record is unknown, never proof of no launch.
"""

import hashlib
import json
import os
import re
import stat
from pathlib import Path

from dsnnml.service.pod_process_identity import capture_pod_process, observe_pod_process

CONTRACT = "pod-process-ownership-v1"
LIMIT = 16384


def _digest(raw):
    return hashlib.sha256(raw).hexdigest()


def _hash(value):
    return type(value) is str and re.fullmatch(r"[0-9a-f]{64}", value) is not None


def _path(value):
    path = Path(value)
    if not path.is_absolute() or path.resolve() != path or path.is_symlink():
        raise ValueError("ownership record requires an absolute nonredirected path")
    return path


def _binding(run_id, component, request_sha256):
    if (type(run_id) is not str or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", run_id)
            or component not in {"PODProjection", "PODIdentification"} or not _hash(request_sha256)):
        raise ValueError("invalid POD ownership binding")
    return {"run_id": run_id, "component": component, "request_sha256": request_sha256}


def record_pod_ownership(path, *, run_id, component, request_sha256, owner_pid, node_pid, run_pid=None):
    """Capture already-owned gated processes; exclusively write/fsync one record.

    Does not create directories or overwrite records. Caller persists the
    returned digest in trusted Run state BEFORE opening the algorithm gate.
    Process-creation or storage failure must leave that gate closed.
    """
    binding = _binding(run_id, component, request_sha256)
    path = _path(path)
    pids = {"owner": owner_pid, "node": node_pid}
    if run_pid is not None:
        pids["run"] = run_pid
    if any(type(pid) is not int for pid in pids.values()) or len(set(pids.values())) != len(pids):
        raise ValueError("ownership requires distinct process identities")
    records = {role: capture_pod_process(pid) for role, pid in pids.items()}
    scopes = [item["identity"]["scope"] for item in records.values()]
    if any(scope != scopes[0] for scope in scopes):
        raise ValueError("process ownership scopes differ")
    value = {"contract": CONTRACT, **binding, "processes": records}
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if len(raw) > LIMIT:
        raise ValueError("ownership record exceeds bounds")
    with path.open("xb") as stream:
        stream.write(raw)
        stream.flush()
        os.fsync(stream.fileno())
    return {"sha256": _digest(raw), **binding}


def inspect_pod_ownership(path, *, expected_sha256, run_id, component, request_sha256, owner_must_be_stopped,
                          expected_processes=None):
    """Read only: stopped/running/unknown for recorded processes, not Run eligibility.

    owner_must_be_stopped is a server lifecycle decision: a normally supervised
    failed Run may leave its service alive; a restarted orphan must not do so.
    Arbitrary descendants, queued intent and unrecorded launches are NOT covered.
    """
    result = {"scope": "recorded_processes_only", "status": "unknown", "reason": "record_invalid",
              "processes": {}, "retry_authorized": False}
    try:
        binding = _binding(run_id, component, request_sha256)
        if not _hash(expected_sha256) or type(owner_must_be_stopped) is not bool:
            return result
        path = _path(path)
        if not stat.S_ISREG(path.stat().st_mode):
            return result
        with path.open("rb") as stream:
            if not stat.S_ISREG(os.fstat(stream.fileno()).st_mode):
                return result
            raw = stream.read(LIMIT + 1)
        if len(raw) > LIMIT or _digest(raw) != expected_sha256:
            return {**result, "reason": "record_digest_mismatch"}
        record = json.loads(raw)
        if (type(record) is not dict or set(record) != {"contract", "run_id", "component", "request_sha256", "processes"}
                or record["contract"] != CONTRACT or any(record[key] != value for key, value in binding.items())):
            return {**result, "reason": "record_binding_mismatch"}
        entries = record["processes"]
        if expected_processes is not None and entries != expected_processes:
            return {**result, "reason": "record_process_binding_mismatch"}
        if type(entries) is not dict or set(entries) not in ({"owner", "node"}, {"owner", "run", "node"}):
            return result
        for entry in entries.values():
            if type(entry) is not dict or set(entry) != {"identity", "sha256"}:
                return result
        ids = [entry["identity"]["pid"] for entry in entries.values()]
        if len(set(ids)) != len(ids):
            return result
        reports = {role: observe_pod_process(entry["identity"], expected_sha256=entry["sha256"])
                   for role, entry in entries.items()}
        result["processes"] = reports
        # Any unknown observation, even the service, means provenance incomplete.
        if any(report["status"] == "unknown" for report in reports.values()):
            return {**result, "reason": "process_observation_unknown"}
        required = set(reports) if owner_must_be_stopped else set(reports) - {"owner"}
        if any(reports[role]["status"] == "running" for role in required):
            return {**result, "status": "running", "reason": "recorded_process_still_running"}
        return {**result, "status": "stopped", "reason": "recorded_processes_stopped"}
    except (OSError, ValueError, TypeError, KeyError, IndexError, RecursionError):
        return {**result, "reason": "record_unavailable"}
