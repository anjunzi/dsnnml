"""One-launch monotonic budget clock; never recreate time from a reservation.

This local callback is not a serializable child-process lease. The node executor
transfers a private fixed deadline, never this factory, to a spawned child.
A clock is not qualification, launch or settlement evidence.
"""

import hashlib
import os
import threading
import time
from copy import deepcopy

from dsnnml.service.cnn_control_budget import FIELD, _digest, _validate, transition_control_budget
from dsnnml.service.order_repository import OrderConflictError, ReadOnlyRunRepository

_CONSTRUCTION = object()


def _bind_request(repository, reservation, record, plan, request):
    from dsnnml.domain.artifacts import ArtifactRef
    from dsnnml.service.cnn_control_plan import read_control_plan, validate_control_scope
    from dsnnml.service.cnn_execution import _parameters
    from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionRequest
    from dsnnml.training.parameter_control import LearningRateControl

    if type(request) is not NodeExecutionRequest:
        raise ValueError("control budget requires a node request")
    raw = request.to_json()
    frozen = NodeExecutionRequest.from_json(raw)
    value = read_control_plan(plan)
    ledger = record["run"][FIELD]
    if (hashlib.sha256(raw.encode("utf-8")).hexdigest() != reservation["request_sha256"]
            or plan.sha256 != ledger["binding"]["plan_sha256"]
            or value["budget_id"] != ledger["binding"]["budget_id"]
            or frozen.runtime.run_id != reservation["attempt_run_id"]):
        raise OrderConflictError("control budget request binding differs")
    context = NodeExecutionContext(component=frozen.envelope.component, node_id=frozen.envelope.node_id,
        stage_id=frozen.envelope.stage_id, inputs=frozen.envelope.inputs,
        envelope=frozen.envelope, runtime=frozen.runtime)
    parameters = _parameters(context)
    source = frozen.runtime.metadata.get("resume_source_run_id") or ""
    if source and frozen.runtime.metadata.get("control_origin_run_id") != reservation["root_run_id"]:
        raise OrderConflictError("control budget retry origin differs")
    validate_control_scope(context, parameters, LearningRateControl(**value["initial"]), resume_source_run_id=source)
    nodes = record["order"].get("recipe_snapshot", {}).get("nodes", [])
    if (len(nodes) != 1 or nodes[0].get("component") != context.component
            or nodes[0].get("node_id") != context.node_id or parameters != value["parameters"]
            or _digest(nodes[0].get("parameters", {})) != _digest(context.parameters)
            or set(context.inputs) != {"training_data"}):
        raise OrderConflictError("control budget request recipe differs")
    expected = record["order"].get("data_bindings", {}).get(context.node_id + ".training_data")
    artifact = ArtifactRef.from_value(expected)
    if not artifact.checksum or _digest(artifact.to_dict()) != _digest(context.inputs["training_data"].to_dict()):
        raise OrderConflictError("control budget request data differs")
    workspace = (repository.jobs_dir / frozen.runtime.run_id).resolve()
    if frozen.runtime.local_workspace() != workspace:
        raise OrderConflictError("control budget request workspace differs")
    return raw


class ControlBudgetClock:
    def __init__(self, key, reader, root_id, binding, operation, started_ns, request=None, request_json=None):
        if key is not _CONSTRUCTION:
            raise TypeError("use start_control_budget_clock once per pending reservation")
        self._reader = reader
        self._root_id = root_id
        self._binding = deepcopy(binding)
        self._operation = deepcopy(operation)
        self._pid = os.getpid()
        self._started_ns = started_ns
        self._last_ns = started_ns
        self._deadline_ns = started_ns + operation["reserved_ms"] * 1000000
        self._lock = threading.Lock()
        self._request = request
        self._request_json = request_json

    def __reduce_ex__(self, protocol):
        raise TypeError("control budget clock cannot be serialized or copied across owners")

    def _now(self):
        if os.getpid() != self._pid:
            raise OrderConflictError("control budget clock belongs to another process")
        now = time.monotonic_ns()
        if type(now) is not int or now < self._last_ns:
            raise ValueError("invalid or backward control budget clock")
        self._last_ns = now
        return now

    def __call__(self):
        with self._lock:
            return self._remaining()

    def _remaining(self):
        self._now()
        if self._request is not None and self._request.to_json() != self._request_json:
            raise OrderConflictError("control budget request changed after binding")
        record = self._reader.get_run_with_order(self._root_id)
        if record is None or FIELD not in record["run"]:
            raise OrderConflictError("control budget authority missing")
        ledger = record["run"][FIELD]
        _validate(ledger, self._binding)
        if self._binding["order_sha256"] != _digest(record["order"]):
            raise OrderConflictError("control budget order changed")
        current = ledger["operations"].get(self._operation["operation_id"])
        if (current != self._operation or ledger["active"] != self._operation["operation_id"]
                or current["state"] != "started"):
            raise OrderConflictError("control budget clock no longer owns active reservation")
        attempt = self._reader.get_run_with_order(self._operation["attempt_run_id"])
        if (attempt is None or attempt["run"].get("status") not in {"pending", "running"}
                or attempt["run"].get("root_job_id") != self._root_id or attempt["order"] != record["order"]
                or record["run"].get("status") not in {"pending", "running", "failed"}):
            raise OrderConflictError("control budget attempt no longer active")
        # Include the time spent reading authority, not only the first sample.
        now = self._now()
        return max(0, self._deadline_ns - now) / 1000000000.

    def elapsed_seconds(self):
        """Owner measurement, not proof of process exit or a settlement permit."""
        with self._lock:
            return (self._now() - self._started_ns) / 1000000000.


def start_control_budget_clock(repository, reservation, *, request=None, plan=None):
    """Consume the pending gate exactly once and start its fixed local deadline.

    Start measurement before authority IO/transaction, so waiting cannot grant
    extra time. Any failure after consuming the gate leaves its charge/owner;
    callers must reconcile from supervisor evidence, never reopen the clock.
    Execution wiring must supply both request and plan; omission remains only
    for the low-level clock primitive. Binding is not policy qualification.
    """
    started_ns = time.monotonic_ns()
    if type(started_ns) is not int or started_ns < 0:
        raise ValueError("invalid control budget start clock")
    if type(reservation) is not dict:
        raise ValueError("invalid control budget reservation")
    reservation = deepcopy(reservation)
    record = repository.get_run_with_order(reservation.get("root_run_id"))
    if record is None or FIELD not in record["run"]:
        raise OrderConflictError("control budget authority missing")
    ledger = record["run"][FIELD]
    _validate(ledger, ledger["binding"])
    request_json = None
    if request is not None or plan is not None:
        if request is None or plan is None:
            raise ValueError("control request and plan must be supplied together")
        request_json = _bind_request(repository, reservation, record, plan, request)
    if not transition_control_budget(repository, reservation, start=True):
        raise OrderConflictError("control budget start already consumed")
    operation = {key: reservation[key] for key in (
        "operation_id", "attempt_run_id", "request_sha256", "reserved_ms")}
    operation["state"] = "started"
    clock = ControlBudgetClock(_CONSTRUCTION, ReadOnlyRunRepository(repository.db_path),
                              reservation["root_run_id"], ledger["binding"], operation, started_ns,
                              request, request_json)
    if clock() <= 0:
        raise TimeoutError("control budget exhausted before execution")
    return clock
