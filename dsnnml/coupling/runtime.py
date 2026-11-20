"""Single-owner steady coupling runtime with durable, non-replaying receipts.

The process owns a dedicated evidence directory.  A crashed or interrupted run
is never resumed or repeated automatically: a receipt without a final result is
reported as unknown.  This is not a general-purpose workflow engine.
"""
from __future__ import annotations

import copy
import hashlib
import json
import os
import tempfile
import threading
import uuid
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

from .operator_adapter import OperatorAdapter
from .rom_decision import rank_costs
from .solver_group import ConservationRequirement, NodeSpec, PortSpec, SolverConfig, SolverGroup, VariableSpec


class CouplingRuntimeError(RuntimeError):
    def __init__(self, code, message, http_status=409):
        super().__init__(message)
        self.code, self.http_status = code, http_status


def _canonical(value):
    return json.dumps(value, allow_nan=False, sort_keys=True, ensure_ascii=False, separators=(",", ":"))


def _digest(value):
    return hashlib.sha256(_canonical(value).encode("utf-8")).hexdigest()


def _write_json(path, value):
    encoded = _canonical(value).encode("utf-8")
    descriptor, temporary = tempfile.mkstemp(prefix=".receipt-", dir=str(path.parent))
    try:
        with os.fdopen(descriptor, "wb") as stream:
            stream.write(encoded)
            stream.flush()
            os.fsync(stream.fileno())
        os.replace(temporary, str(path))
        if os.name == "posix":
            descriptor = os.open(str(path.parent), os.O_RDONLY)
            try:
                os.fsync(descriptor)
            finally:
                os.close(descriptor)
    finally:
        if os.path.exists(temporary):
            os.unlink(temporary)


class _Ownership:
    def __init__(self, directory):
        self.stream = open(str(directory / ".runtime-owner.lock"), "a+b")
        try:
            if os.name == "posix":
                import fcntl
                fcntl.flock(self.stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
            elif os.name == "nt":
                import msvcrt
                self.stream.seek(0)
                self.stream.write(b"0")
                self.stream.flush()
                self.stream.seek(0)
                msvcrt.locking(self.stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                raise RuntimeError("exclusive runtime ownership unsupported on this OS")
        except BaseException:
            self.stream.close()
            raise CouplingRuntimeError("COUPLING_OWNER_ACTIVE", "证据目录已有所有者，或无法确认独占。")

    def close(self):
        self.stream.close()


class CouplingRuntime:
    """Serial execution, a bounded queue and on-disk idempotency across restarts.

    ``registry_identity`` must describe the actual immutable group/model
    definitions; ``load_runtime`` derives it from the full trusted JSON file.
    Each external solver case must also be owned exclusively by this runtime.
    """
    def __init__(self, groups, *, evidence_dir, registry_identity, max_pending=8):
        if not groups or any(not isinstance(k, str) or not k or not isinstance(v, SolverGroup)
                             for k, v in groups.items()):
            raise ValueError("register at least one named SolverGroup")
        if type(max_pending) is not int or not 1 <= max_pending <= 64:
            raise ValueError("max_pending must be between 1 and 64")
        self.groups = dict(groups)
        self.configuration_sha256 = _digest(registry_identity)
        self.directory = Path(evidence_dir).resolve()
        self.directory.mkdir(parents=True, exist_ok=True)
        self._owner = _Ownership(self.directory)
        self._lock = threading.Lock()
        self._condition = threading.Condition(self._lock)
        self._execution_lock = threading.Lock()
        self._executor = ThreadPoolExecutor(max_workers=1, thread_name_prefix="steady-coupling")
        self._active = set()
        self._closed = False
        self._max_pending = max_pending
        self._latch = self.directory / ".state-unknown.json"
        self._unsafe = self._latch.exists()
        # Even a new adapter/session cannot erase evidence of an unfinished call.
        for path in self.directory.glob("*.json"):
            if path == self._latch:
                continue
            try:
                prior = json.loads(path.read_text(encoding="utf-8"))
                uncertain = prior.get("status") in {"pending", "running", "state_unknown"}
            except (ValueError, OSError, AttributeError):
                uncertain = True
            if uncertain:
                self._mark_unknown("PREVIOUS_RUN_REQUIRES_RECONCILIATION", path.stem)
                break

    def _mark_unknown(self, reason, run_id):
        self._unsafe = True
        _write_json(self._latch, {"reason": reason, "run_id": run_id,
                                "configuration_sha256": self.configuration_sha256,
                                "automatic_clear": False})

    def close(self):
        with self._condition:
            if self._closed:
                return
            self._closed = True
            while self._active:
                self._condition.wait()
        self._executor.shutdown(wait=True)
        # A synchronous caller may still own the model instances.
        with self._execution_lock:
            seen = set()
            for group in self.groups.values():
                for node in group.nodes:
                    if id(node.adapter) in seen:
                        continue
                    seen.add(id(node.adapter))
                    close = getattr(node.adapter, "close", None)
                    if close:
                        close()
            self._owner.close()

    def list_groups(self):
        return [{"group_id": key, "node_ids": [n.node_id for n in group.nodes],
                 "variables": [{"name": v.name, "unit": v.unit, "shape": list(v.shape)} for v in group.variables],
                 "solver_method": group.config.method,
                 "configuration_sha256": self.configuration_sha256}
                for key, group in self.groups.items()]

    def preflight(self, group_id):
        group = self.groups[group_id]
        if not self._execution_lock.acquire(blocking=False):
            raise CouplingRuntimeError("COUPLING_BUSY", "运行中不能重新检查同一模型会话。")
        try:
            with self._lock:
                if self._closed:
                    raise CouplingRuntimeError("COUPLING_RUNTIME_CLOSED", "运行器已关闭。", 503)
            nodes, ready = {}, True
            for node in group.nodes:
                try:
                    check = getattr(node.adapter, "preflight", None)
                    report = check() if check else {"ready": True, "capabilities": dict(node.adapter.capabilities())}
                    nodes[node.node_id] = report
                    ready = ready and (report.get("ready") is True or report.get("status") in {"ready", "protocol_verified"})
                except Exception as exc:
                    ready = False
                    nodes[node.node_id] = {"ready": False, "error_type": type(exc).__name__}
            return {"group_id": group_id, "ready": ready and not self._unsafe,
                    "state_known": not self._unsafe, "nodes": nodes,
                    "real_model_engineering_validation": "not_granted_by_preflight",
                    "configuration_sha256": self.configuration_sha256}
        finally:
            self._execution_lock.release()

    def _path(self, group_id, key):
        if group_id not in self.groups:
            raise KeyError(group_id)
        if not isinstance(key, str) or not key.strip() or len(key) > 128:
            raise ValueError("idempotency_key must have 1..128 nonblank characters")
        return self.directory / (_digest({"group_id": group_id, "key": key}) + ".json")

    def get_result(self, group_id, key):
        path = self._path(group_id, key)
        with self._lock:
            if not path.exists():
                raise CouplingRuntimeError("COUPLING_RESULT_NOT_FOUND", "未找到对应运行回执。", 404)
            record = self._read_receipt(path)
            if record["status"] in {"pending", "running"} and record["run_id"] not in self._active:
                record["status"] = "state_unknown"
                record["reason"] = "INTERRUPTED_RUN_REQUIRES_RECONCILIATION"
            return record

    @staticmethod
    def _read_receipt(path):
        try:
            record = json.loads(path.read_text(encoding="utf-8"))
            if not isinstance(record, dict) or not {
                    "status", "run_id", "request_sha256", "configuration_sha256",
                    "group_id", "initial_state", "result"}.issubset(record):
                raise ValueError("incomplete receipt")
            if record["status"] not in {"pending", "running", "converged", "not_converged",
                                        "failed", "state_unknown", "blocked"}:
                raise ValueError("invalid receipt status")
            if not isinstance(record["run_id"], str) or len(record["run_id"]) != 32:
                raise ValueError("invalid receipt run identity")
            _canonical(record)
            return record
        except (ValueError, OSError, TypeError) as exc:
            raise CouplingRuntimeError("COUPLING_RECEIPT_UNREADABLE", "运行回执不可读；不得自动重算。") from exc

    def _prepare(self, group_id, state, key):
        path = self._path(group_id, key)
        # Validate input shape/types/finite values before any submission or call.
        group = self.groups[group_id]
        from .solver_group import _array
        if not isinstance(state, dict) or set(state) != {v.name for v in group.variables}:
            raise ValueError("initial_state must contain exactly the registered variables")
        clean = {v.name: _array(state[v.name], PortSpec(v.unit, v.shape), v.name).tolist() for v in group.variables}
        request_sha = _digest({"configuration_sha256": self.configuration_sha256,
                               "group_id": group_id, "initial_state": clean})
        with self._lock:
            if self._closed:
                raise CouplingRuntimeError("COUPLING_RUNTIME_CLOSED", "运行器已关闭。", 503)
            if path.exists():
                record = self._read_receipt(path)
                if record.get("request_sha256") != request_sha:
                    raise CouplingRuntimeError("IDEMPOTENCY_CONFLICT", "同一幂等键已绑定不同输入或模型配置。")
                record["idempotent_replay"] = True
                if record["status"] in {"pending", "running"} and record["run_id"] not in self._active:
                    record["status"] = "state_unknown"
                    record["reason"] = "INTERRUPTED_RUN_REQUIRES_RECONCILIATION"
                return path, record, False
            if self._unsafe or self._latch.exists():
                raise CouplingRuntimeError("COUPLING_STATE_UNKNOWN", "先前运行状态未知；需核实远端停止并恢复已知基线，禁止换键重算。")
            if len(self._active) >= self._max_pending:
                raise CouplingRuntimeError("COUPLING_QUEUE_FULL", "耦合运行队列已满。", 429)
            record = {"schema_version": "1.0", "run_id": uuid.uuid4().hex,
                      "group_id": group_id, "status": "pending", "idempotent_replay": False,
                      "configuration_sha256": self.configuration_sha256,
                      "request_sha256": request_sha, "initial_state": clean, "result": None}
            _write_json(path, record)
            self._active.add(record["run_id"])
            return path, record, True

    def _execute(self, path, record):
        with self._execution_lock:
            try:
                record = copy.deepcopy(record)
                if self._unsafe or self._latch.exists():
                    record["status"] = "blocked"
                    record["reason"] = "PRIOR_UNKNOWN_STATE_BLOCKS_QUEUED_RUN"
                    _write_json(path, record)
                    return copy.deepcopy(record)
                record["status"] = "running"
                _write_json(path, record)
                result = self.groups[record["group_id"]].solve(record["initial_state"], run_id=record["run_id"]).to_dict()
                cost_rows = []
                for name, cost in result["costs"].items():
                    source = result["provenance"].get(name, {}).get("source_kind", "unknown")
                    seconds = sum(v for k, v in cost.items() if k.endswith("_seconds") and isinstance(v, (float, int)))
                    cost_rows.append({"node_id": name, "elapsed_seconds": seconds,
                                      "evaluations": cost["evaluation_count"], "source_kind": source})
                try:
                    result["cost_ranking"] = rank_costs(cost_rows)
                except ValueError as exc:
                    result["cost_ranking"] = {"status": "unavailable", "error_type": type(exc).__name__}
                record["result"] = result
                record["status"] = result["status"]
                if result["status"] == "state_unknown":
                    self._mark_unknown("MODEL_STATE_UNKNOWN", record["run_id"])
                _write_json(path, record)
                return copy.deepcopy(record)
            except Exception as exc:
                # Unexpected errors after a call are not an authorization to retry.
                record["status"] = "state_unknown"
                record["reason"] = "EXECUTION_OR_RECEIPT_FAILURE"
                record["error_type"] = type(exc).__name__
                try:
                    self._mark_unknown("EXECUTION_OR_RECEIPT_FAILURE", record["run_id"])
                    _write_json(path, record)
                except OSError:
                    pass
                return copy.deepcopy(record)
            finally:
                with self._condition:
                    self._active.discard(record["run_id"])
                    self._condition.notify_all()

    def solve(self, group_id, initial_state, idempotency_key):
        path, record, created = self._prepare(group_id, initial_state, idempotency_key)
        return self._execute(path, record) if created else record

    def submit(self, group_id, initial_state, idempotency_key):
        path, record, created = self._prepare(group_id, initial_state, idempotency_key)
        if created:
            try:
                self._executor.submit(self._execute, path, copy.deepcopy(record))
            except RuntimeError:
                record["status"] = "blocked"
                record["reason"] = "DISPATCH_FAILED_BEFORE_MODEL_CALL"
                try:
                    _write_json(path, record)
                finally:
                    with self._condition:
                        self._active.discard(record["run_id"])
                        self._condition.notify_all()
        return copy.deepcopy(record)


def _ports(values):
    return {name: PortSpec(unit=spec["unit"], shape=tuple(spec.get("shape", []))) for name, spec in values.items()}


def load_runtime(configuration, *, evidence_dir):
    """Load a trusted local JSON object; this is never an HTTP request field."""
    from .high_fidelity import HighFidelityHTTPAdapter, HighFidelityRegistration

    if configuration.get("schema_version") != "1.0" or set(configuration) != {"schema_version", "models", "groups"}:
        raise ValueError("invalid coupling registry root")
    adapters, groups = {}, {}
    for model_id, raw in configuration["models"].items():
        fields = dict(raw)
        fields["inputs"], fields["outputs"] = _ports(fields["inputs"]), _ports(fields["outputs"])
        if fields.get("model_id") != model_id:
            raise ValueError("registration key must equal model_id")
        adapters[model_id] = HighFidelityHTTPAdapter(HighFidelityRegistration(**fields))
    for group_id, raw in configuration["groups"].items():
        if set(raw) - {"variables", "nodes", "solver", "conservation_requirements"}:
            raise ValueError("unknown group configuration field")
        variables = []
        for spec in raw["variables"]:
            fields = dict(spec)
            fields["shape"] = tuple(fields.get("shape", []))
            variables.append(VariableSpec(**fields))
        nodes = []
        for spec in raw["nodes"]:
            node = dict(spec)
            model = node.pop("model", None)
            operation = node.pop("operator", None)
            if (model is None) == (operation is None):
                raise ValueError("node must select exactly one registered model or operator")
            if model is not None:
                adapter = adapters[model]
                inputs, outputs = adapter.registration.inputs, adapter.registration.outputs
            else:
                inputs, outputs = _ports(node.pop("input_specs")), _ports(node.pop("output_specs"))
                adapter = OperatorAdapter(operation, node.pop("configuration"), inputs, outputs,
                                          node.pop("output_fields"))
            nodes.append(NodeSpec(adapter=adapter, input_specs=inputs, output_specs=outputs, **node))
        groups[group_id] = SolverGroup(variables, nodes, SolverConfig(**raw.get("solver", {})),
                                      [ConservationRequirement(**c) for c in raw.get("conservation_requirements", [])])
    return CouplingRuntime(groups, evidence_dir=evidence_dir, registry_identity=configuration)
