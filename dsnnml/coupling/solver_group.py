"""Transactional, bounded steady-state partitioned coupling.

All interfaces are explicitly shaped, SI-unit-labelled JSON scalars/arrays.  A
group implements a sequential Gauss--Seidel fixed-point map.  Convergence is
measured BEFORE relaxation; a small relaxation factor cannot claim convergence.

Checkpoints are adapter-owned opaque, immutable objects.  They must remain
restorable until ``solve`` returns, including after another model has committed.
This provides compensation on failure, not distributed atomic commit or durable
process-crash recovery.  A failed restore makes the whole group state unknown.
Even stateless remote models must prove quiescence after an uncertain call;
statelessness alone does not imply that a timed-out external task has stopped.
Synchronous adapters must enforce their own transport/solver timeout; the group
also checks observed elapsed time, but cannot forcibly interrupt Python code.
"""

from __future__ import annotations

import copy
import json
import math
import time
import uuid
from dataclasses import dataclass, field
from typing import Any, Dict, List, Mapping, Optional, Protocol, Sequence, Tuple

import numpy as np

MAX_STATE_VALUES = 65536
MAX_NODES = 64
MAX_ITERATIONS = 1000
MAX_EVALUATIONS = 10000
MAX_METADATA_BYTES = 1048576


@dataclass(frozen=True)
class PortSpec:
    """Exact array shape (``()`` means scalar) and explicit SI unit expression."""

    unit: str
    shape: Tuple[int, ...] = ()


@dataclass(frozen=True)
class VariableSpec:
    name: str
    unit: str
    shape: Tuple[int, ...] = ()
    atol: float = 1e-8
    rtol: float = 1e-6
    scale: float = 1.0


@dataclass(frozen=True)
class Evaluation:
    outputs: Dict[str, Any]
    converged: bool
    output_units: Dict[str, str]
    diagnostics: Dict[str, Any] = field(default_factory=dict)
    provenance: Dict[str, Any] = field(default_factory=dict)


class ModelAdapter(Protocol):
    def capabilities(self) -> Mapping[str, Any]:
        """Include state_mode='stateless' or 'checkpoint_restore'."""
        ...

    def checkpoint(self) -> Any:
        ...

    def restore(self, snapshot: Any) -> None:
        """Return only after recovery AND quiescence are established, else raise."""
        ...

    def evaluate(self, inputs: Dict[str, Any], *, evaluation_id: str,
                 timeout_seconds: float) -> Evaluation:
        ...

    def commit(self, evaluation_id: str) -> None:
        ...


@dataclass(frozen=True)
class NodeSpec:
    node_id: str
    adapter: ModelAdapter
    input_bindings: Dict[str, str]
    output_bindings: Dict[str, str]
    input_specs: Dict[str, PortSpec]
    output_specs: Dict[str, PortSpec]
    fixed_inputs: Dict[str, Any] = field(default_factory=dict)


@dataclass(frozen=True)
class ConservationRequirement:
    """Required nonnegative normalized diagnostic, evaluated on final fields."""

    node_id: str
    metric: str
    tolerance: float


@dataclass(frozen=True)
class SolverConfig:
    method: str = "fixed"
    omega: float = 0.5
    omega_min: float = 0.05
    omega_max: float = 1.0
    max_iterations: int = 100
    max_evaluations: int = 1000
    timeout_seconds: float = 300.0
    model_timeout_seconds: float = 60.0
    divergence_factor: float = 4.0
    divergence_patience: int = 3


@dataclass
class SolverResult:
    status: str
    reason: str
    run_id: str
    iterations: int
    state: Optional[Dict[str, Any]]
    last_trial_state: Dict[str, Any]
    committed: bool
    restored: bool
    history: List[Dict[str, Any]]
    costs: Dict[str, Dict[str, Any]]
    evaluations: List[Dict[str, Any]]
    provenance: Dict[str, Dict[str, Any]]
    elapsed_seconds: float
    rollback_errors: Dict[str, str] = field(default_factory=dict)
    error: Optional[str] = None

    def to_dict(self) -> Dict[str, Any]:
        from dataclasses import asdict
        result = asdict(self)
        result["schema_version"] = "1.0"
        result["mode"] = "steady_gauss_seidel"
        result["state_known"] = self.status != "state_unknown"
        result["last_trial_diagnostic_only"] = not self.committed
        return result


class _Abort(Exception):
    def __init__(self, reason: str, status: str = "failed", message: str = ""):
        super().__init__(message or reason)
        self.reason = reason
        self.status = status


def _positive(value: Any, name: str, *, zero: bool = False) -> float:
    if isinstance(value, (bool, str)) or not isinstance(value, (int, float, np.number)):
        raise ValueError("{} must be numeric".format(name))
    result = float(value)
    if not math.isfinite(result) or (result < 0 if zero else result <= 0):
        raise ValueError("{} must be finite and {}".format(name, "nonnegative" if zero else "positive"))
    return result


def _port(spec: PortSpec, label: str) -> None:
    if not isinstance(spec, PortSpec) or not isinstance(spec.unit, str) or not spec.unit.strip():
        raise ValueError("{} requires an explicit SI unit (use '1' for dimensionless)".format(label))
    if not isinstance(spec.shape, tuple) or any(
            isinstance(n, bool) or not isinstance(n, int) or n < 1 for n in spec.shape):
        raise ValueError("{} shape must be a tuple of positive integers".format(label))
    size = 1
    for dimension in spec.shape:
        size *= dimension
    if len(spec.shape) > 4 or size > MAX_STATE_VALUES:
        raise ValueError("{} exceeds rank/element limits".format(label))


def _array(value: Any, spec: PortSpec, label: str) -> np.ndarray:
    # NumPy promotes [True, 1.0] to float64.  Inspect JSON containers first so a
    # mixed Boolean/numeric array cannot bypass the numeric contract.
    pending = [(value, 0)]
    inspected = 0
    while pending:
        item, depth = pending.pop()
        inspected += 1
        if inspected > MAX_STATE_VALUES * 5 + 8 or depth > 4:
            raise ValueError("{} exceeds numeric container limits".format(label))
        if isinstance(item, (bool, np.bool_)):
            raise ValueError("{} must not contain Boolean values".format(label))
        if isinstance(item, (list, tuple)):
            if len(item) > MAX_STATE_VALUES:
                raise ValueError("{} exceeds numeric container limits".format(label))
            pending.extend((element, depth + 1) for element in item)
    try:
        raw = np.asarray(value)
        if raw.dtype.kind not in "iuf" or raw.shape != spec.shape:
            raise ValueError("{} has invalid numeric type or shape; expected {}".format(label, spec.shape))
        result = raw.astype(np.float64, copy=True)
    except (ValueError, TypeError, OverflowError) as exc:
        raise ValueError("{} must be finite numeric data with shape {}".format(label, spec.shape)) from exc
    if not np.isfinite(result).all():
        raise ValueError("{} contains non-finite values".format(label))
    return result


def _json_state(state: Mapping[str, np.ndarray]) -> Dict[str, Any]:
    return {key: value.tolist() for key, value in state.items()}


def _json_metadata(value: Any, label: str) -> Dict[str, Any]:
    """Reject non-finite/non-JSON evidence before it enters a success result."""
    if not isinstance(value, dict) or any(not isinstance(key, str) for key in value):
        raise ValueError("{} must be a JSON object with string keys".format(label))
    try:
        encoded = json.dumps(value, allow_nan=False, ensure_ascii=False, separators=(",", ":"))
    except (ValueError, TypeError, OverflowError, RecursionError) as exc:
        raise ValueError("{} must contain finite JSON values".format(label)) from exc
    if len(encoded.encode("utf-8")) > MAX_METADATA_BYTES:
        raise ValueError("{} exceeds metadata size limit".format(label))
    return json.loads(encoded)


class SolverGroup:
    """A reusable group definition; each solve has independent iteration history.

    Adapters are mutable external resources: concurrent ``solve`` calls using the
    same instances are unsupported.  Every declared state variable has exactly
    one output writer, and every bound port has a matching shape and unit.  No
    implicit unit conversion, broadcasting, or shape changes are performed.
    """

    def __init__(self, variables: Sequence[VariableSpec], nodes: Sequence[NodeSpec],
                 config: Optional[SolverConfig] = None,
                 conservation_requirements: Sequence[ConservationRequirement] = ()):
        self.variables = tuple(variables)
        self.nodes = tuple(nodes)
        self.config = config or SolverConfig()
        self.conservation_requirements = tuple(conservation_requirements)
        self._validate_definition()

    def _validate_definition(self) -> None:
        cfg = self.config
        if cfg.method not in ("fixed", "aitken"):
            raise ValueError("method must be fixed or aitken")
        for name in ("max_iterations", "max_evaluations", "divergence_patience"):
            value = getattr(cfg, name)
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("{} must be a positive integer".format(name))
        if cfg.max_iterations > MAX_ITERATIONS or cfg.max_evaluations > MAX_EVALUATIONS:
            raise ValueError("iteration/evaluation hard limit exceeded")
        for name in ("omega", "omega_min", "omega_max", "timeout_seconds",
                     "model_timeout_seconds", "divergence_factor"):
            _positive(getattr(cfg, name), name)
        if not 0 < cfg.omega_min <= cfg.omega <= cfg.omega_max <= 1:
            raise ValueError("require 0 < omega_min <= omega <= omega_max <= 1")
        if cfg.divergence_factor <= 1:
            raise ValueError("divergence_factor must exceed one")
        if cfg.timeout_seconds > 86400 or cfg.model_timeout_seconds > 86400:
            raise ValueError("time budget cannot exceed 86400 seconds")
        if not self.variables or not self.nodes:
            raise ValueError("at least one state variable and one node are required")
        if len(self.nodes) > MAX_NODES:
            raise ValueError("node limit exceeded")
        by_name = {}
        total_values = 0
        for spec in self.variables:
            if not isinstance(spec.name, str) or not spec.name or spec.name in by_name:
                raise ValueError("state variable names must be nonempty and unique")
            _port(PortSpec(spec.unit, spec.shape), spec.name)
            _positive(spec.atol, spec.name + ".atol")
            _positive(spec.rtol, spec.name + ".rtol", zero=True)
            _positive(spec.scale, spec.name + ".scale")
            if spec.rtol > 1:
                raise ValueError("relative tolerance cannot exceed one")
            size = 1
            for dimension in spec.shape:
                size *= dimension
            total_values += size
            by_name[spec.name] = spec
        if total_values > MAX_STATE_VALUES:
            raise ValueError("total state elements exceed 65536")
        self._variables = by_name
        writers = {}
        node_ids = set()
        for node in self.nodes:
            if not isinstance(node.node_id, str) or not node.node_id or node.node_id in node_ids:
                raise ValueError("node ids must be nonempty and unique")
            node_ids.add(node.node_id)
            if set(node.input_bindings) & set(node.fixed_inputs):
                raise ValueError("a port cannot be bound and fixed")
            if set(node.input_specs) != set(node.input_bindings) | set(node.fixed_inputs):
                raise ValueError("every input port must have exactly one source and spec")
            if set(node.output_specs) != set(node.output_bindings) or not node.output_bindings:
                raise ValueError("every output port must have exactly one state binding and spec")
            for role, bindings, specs in (("input", node.input_bindings, node.input_specs),
                                           ("output", node.output_bindings, node.output_specs)):
                for port, variable in bindings.items():
                    if not isinstance(port, str) or not port or variable not in by_name:
                        raise ValueError("unknown or invalid {} binding".format(role))
                    _port(specs[port], node.node_id + "." + port)
                    target = by_name[variable]
                    if specs[port] != PortSpec(target.unit, target.shape):
                        raise ValueError("unit/shape mismatch at {}.{}".format(node.node_id, port))
                    if role == "output":
                        if variable in writers:
                            raise ValueError("state variable {} has multiple writers".format(variable))
                        writers[variable] = node.node_id
            for port, value in node.fixed_inputs.items():
                _port(node.input_specs[port], node.node_id + "." + port)
                _array(value, node.input_specs[port], node.node_id + "." + port)
        if set(writers) != set(by_name):
            raise ValueError("every state variable must have exactly one writer")
        seen = set()
        for requirement in self.conservation_requirements:
            if requirement.node_id not in node_ids or not requirement.metric:
                raise ValueError("conservation requirement must name an existing node and metric")
            key = (requirement.node_id, requirement.metric)
            if key in seen:
                raise ValueError("duplicate conservation requirement")
            seen.add(key)
            _positive(requirement.tolerance, "conservation tolerance", zero=True)

    def solve(self, initial_state: Dict[str, Any], *, run_id: Optional[str] = None) -> SolverResult:
        """Evaluate and commit one converged steady state, or restore the group.

        On failure ``state`` is None; ``last_trial_state`` is diagnostic only.
        Restore operations use the adapter's independent recovery timeout, even
        when the evaluation budget/deadline has been exhausted.
        """
        if set(initial_state) != set(self._variables):
            raise ValueError("initial_state must contain exactly the declared variables")
        state = {v.name: _array(initial_state[v.name], PortSpec(v.unit, v.shape), v.name)
                 for v in self.variables}
        if run_id is not None and (not isinstance(run_id, str) or not run_id.strip()):
            raise ValueError("run_id must be a nonempty string")
        run_id = run_id or uuid.uuid4().hex
        cfg = self.config
        started = time.monotonic()
        deadline = started + cfg.timeout_seconds
        history: List[Dict[str, Any]] = []
        evaluations: List[Dict[str, Any]] = []
        provenance: Dict[str, Dict[str, Any]] = {}
        costs = {n.node_id: {
            "evaluation_count": 0, "failed_evaluation_count": 0,
            "evaluation_seconds": 0.0, "checkpoint_seconds": 0.0,
            "restore_seconds": 0.0, "restore_count": 0,
            "commit_seconds": 0.0, "capabilities_seconds": 0.0,
        } for n in self.nodes}
        snapshots: Dict[str, Any] = {}
        state_modes = {}
        last_trial = _json_state(state)
        rollback_errors: Dict[str, str] = {}
        restored = False
        committed = False
        status, reason, error = "not_converged", "max_iterations", None
        final_state = None
        final_evaluation_ids = {}
        current_iteration = 0
        previous_residual = None
        previous_fixed_norm = None
        growth_count = 0
        omega = cfg.omega
        setter_nodes = []
        failure_restore_attempted = False
        current_node_id = None
        error_state_unknown = False

        def remaining() -> float:
            seconds = deadline - time.monotonic()
            if seconds <= 0:
                raise _Abort("time_budget_exhausted", "not_converged")
            return seconds

        def timed(node: NodeSpec, operation: str, call):
            tick = time.monotonic()
            try:
                return call()
            finally:
                costs[node.node_id][operation + "_seconds"] += time.monotonic() - tick

        def restore_all() -> Dict[str, str]:
            failures = {}
            for node in reversed(self.nodes):
                if node.node_id not in snapshots:
                    continue
                costs[node.node_id]["restore_count"] += 1
                try:
                    timed(node, "restore", lambda n=node: n.adapter.restore(
                        copy.deepcopy(snapshots[n.node_id])))
                except Exception as exc:
                    failures[node.node_id] = "{}: {}".format(type(exc).__name__, str(exc))
            return failures

        try:
            for node in self.nodes:
                current_node_id = node.node_id
                setter = getattr(node.adapter, "set_deadline", None)
                if callable(setter):
                    setter(deadline)
                    setter_nodes.append(node)
                remaining()
                capabilities = timed(node, "capabilities", node.adapter.capabilities)
                if not isinstance(capabilities, Mapping) or capabilities.get("state_mode") not in (
                        "stateless", "checkpoint_restore"):
                    raise _Abort("checkpoint_capability_required", message=node.node_id)
                state_modes[node.node_id] = capabilities["state_mode"]
            for node in self.nodes:
                current_node_id = node.node_id
                remaining()
                # A stateless local function returns a no-op token.  A stateless
                # remote adapter uses this session token to fence uncertain
                # outstanding work: it must not fake successful recovery.
                snapshots[node.node_id] = timed(node, "checkpoint", node.adapter.checkpoint)

            for iteration in range(1, cfg.max_iterations + 1):
                current_iteration = iteration
                remaining()
                if iteration > 1:
                    rollback_errors = restore_all()
                    if rollback_errors:
                        failure_restore_attempted = True
                        raise _Abort("rollback_failed", "state_unknown")
                candidate = {name: value.copy() for name, value in state.items()}
                conservation = {}
                final_evaluation_ids = {}
                for node in self.nodes:
                    current_node_id = node.node_id
                    call_budget = min(remaining(), cfg.model_timeout_seconds)
                    if len(evaluations) >= cfg.max_evaluations:
                        raise _Abort("evaluation_budget_exhausted", "not_converged")
                    inputs = {port: candidate[name].tolist()
                              for port, name in node.input_bindings.items()}
                    inputs.update({port: _array(value, node.input_specs[port], port).tolist()
                                   for port, value in node.fixed_inputs.items()})
                    evaluation_id = "{}:{}:{}".format(run_id, iteration, node.node_id)
                    record = {"node_id": node.node_id, "evaluation_id": evaluation_id,
                              "iteration": iteration, "success": False,
                              "timeout_seconds": call_budget}
                    evaluations.append(record)
                    costs[node.node_id]["evaluation_count"] += 1
                    tick = time.monotonic()
                    try:
                        result = node.adapter.evaluate(
                            inputs, evaluation_id=evaluation_id, timeout_seconds=call_budget)
                        elapsed = time.monotonic() - tick
                        if elapsed > call_budget:
                            raise _Abort("model_timeout", message=node.node_id)
                        remaining()
                        if not isinstance(result, Evaluation):
                            raise _Abort("invalid_evaluation", message=node.node_id)
                        if getattr(node.adapter, "state_unknown", False) is True:
                            raise _Abort("adapter_state_unproven", message=node.node_id)
                        diagnostics = _json_metadata(result.diagnostics, "diagnostics")
                        model_provenance = _json_metadata(result.provenance, "provenance")
                        if result.converged is not True:
                            raise _Abort("model_not_converged", message=node.node_id)
                        if diagnostics.get("action") == "recompute":
                            raise _Abort("model_requires_recompute", message=node.node_id)
                        if not isinstance(result.outputs, Mapping) or not isinstance(result.output_units, Mapping):
                            raise _Abort("invalid_outputs", message=node.node_id)
                        for port, variable in node.output_bindings.items():
                            if port not in result.outputs or result.output_units.get(port) != node.output_specs[port].unit:
                                raise _Abort("output_contract_mismatch", message=node.node_id + "." + port)
                            candidate[variable] = _array(result.outputs[port], node.output_specs[port],
                                                         node.node_id + "." + port)
                        metrics = diagnostics.get("conservation_residuals", {})
                        for requirement in self.conservation_requirements:
                            if requirement.node_id != node.node_id:
                                continue
                            if not isinstance(metrics, Mapping) or requirement.metric not in metrics:
                                raise _Abort("conservation_evidence_missing", message=node.node_id + "." + requirement.metric)
                            residual = _positive(metrics[requirement.metric], requirement.metric, zero=True)
                            conservation[node.node_id + "." + requirement.metric] = {
                                "residual": residual, "tolerance": requirement.tolerance,
                                "passed": residual <= requirement.tolerance,
                            }
                        record["success"] = True
                        record["diagnostics"] = diagnostics
                        provenance[node.node_id] = model_provenance
                        final_evaluation_ids[node.node_id] = evaluation_id
                        last_trial = _json_state(candidate)
                    except Exception as exc:
                        costs[node.node_id]["failed_evaluation_count"] += 1
                        record["error"] = "{}: {}".format(type(exc).__name__, str(exc))
                        raise
                    finally:
                        elapsed = time.monotonic() - tick
                        costs[node.node_id]["evaluation_seconds"] += elapsed
                        record["elapsed_seconds"] = elapsed

                variable_residuals = {}
                fixed_parts = []
                scaled_max = 0.0
                for variable in self.variables:
                    old, new = state[variable.name], candidate[variable.name]
                    delta = new - old
                    denominator = variable.atol + variable.rtol * np.maximum(
                        np.maximum(np.abs(old), np.abs(new)), variable.scale)
                    if not np.isfinite(denominator).all():
                        raise _Abort("nonfinite_tolerance_scale")
                    normalized = np.abs(delta) / denominator
                    norm = float(np.max(normalized))
                    if not math.isfinite(norm):
                        raise _Abort("nonfinite_residual")
                    variable_residuals[variable.name] = {
                        "max_absolute": float(np.max(np.abs(delta))),
                        "max_normalized": norm, "unit": variable.unit,
                    }
                    scaled_max = max(scaled_max, norm)
                    fixed_parts.append((delta / variable.scale).reshape(-1))
                residual = np.concatenate(fixed_parts)
                fixed_norm = float(np.max(np.abs(residual)))
                if not math.isfinite(fixed_norm):
                    raise _Abort("nonfinite_residual")
                gates_passed = all(item["passed"] for item in conservation.values())
                entry = {"iteration": iteration, "max_scaled_residual": scaled_max,
                         "residuals": variable_residuals, "conservation": conservation,
                         "conservation_passed": gates_passed, "relaxation": omega,
                         "evaluation_ids": dict(final_evaluation_ids)}
                history.append(entry)
                if scaled_max <= 1.0 and gates_passed:
                    remaining()
                    for node in self.nodes:
                        current_node_id = node.node_id
                        remaining()
                        timed(node, "commit", lambda n=node: n.adapter.commit(final_evaluation_ids[n.node_id]))
                        remaining()
                        if getattr(node.adapter, "state_unknown", False) is True:
                            raise _Abort("adapter_state_unproven", message=node.node_id)
                    committed = True
                    status, reason = "converged", "residual_and_conservation_satisfied"
                    final_state = _json_state(candidate)
                    break
                if previous_fixed_norm is not None and fixed_norm > cfg.divergence_factor * previous_fixed_norm:
                    growth_count += 1
                else:
                    growth_count = 0
                if growth_count >= cfg.divergence_patience:
                    raise _Abort("residual_diverging", "not_converged")
                if cfg.method == "aitken" and previous_residual is not None:
                    difference = residual - previous_residual
                    denominator = float(np.dot(difference, difference))
                    floor = np.finfo(float).eps * max(
                        float(np.dot(previous_residual, previous_residual)),
                        float(np.dot(residual, residual)), 1.0)
                    if math.isfinite(denominator) and denominator > floor:
                        trial_omega = -omega * float(np.dot(previous_residual, difference)) / denominator
                        if math.isfinite(trial_omega):
                            omega = min(cfg.omega_max, max(cfg.omega_min, trial_omega))
                        else:
                            omega = cfg.omega
                            entry["aitken_fallback"] = True
                    else:
                        omega = cfg.omega
                        entry["aitken_fallback"] = True
                entry["relaxation"] = omega
                previous_residual = residual.copy()
                previous_fixed_norm = fixed_norm
                for name in state:
                    state[name] = state[name] + omega * (candidate[name] - state[name])
                    if not np.isfinite(state[name]).all():
                        raise _Abort("nonfinite_relaxed_state")
            else:
                if history and not history[-1]["conservation_passed"]:
                    reason = "conservation_not_satisfied"
        except _Abort as exc:
            status, reason, error = exc.status, exc.reason, str(exc)
        except Exception as exc:
            status, reason = "failed", "adapter_or_contract_failure"
            error = "{}: {}".format(type(exc).__name__, str(exc))
            error_state_unknown = getattr(exc, "state_unknown", False) is True
        finally:
            if not committed and not failure_restore_attempted:
                rollback_errors = restore_all()
                if error_state_unknown and current_node_id not in snapshots:
                    rollback_errors[current_node_id or "unknown"] = "uncertain operation has no recoverable checkpoint"
                for node in self.nodes:
                    if getattr(node.adapter, "state_unknown", False) is True:
                        rollback_errors.setdefault(node.node_id, "adapter has not established quiescence/recovery")
                if rollback_errors:
                    status, reason = "state_unknown", "rollback_failed"
                else:
                    restored = True
            for node in setter_nodes:
                try:
                    node.adapter.set_deadline(None)
                except Exception as exc:
                    # A bookkeeping failure is reported; it cannot erase an
                    # already established physical state or fabricate recovery.
                    costs[node.node_id]["deadline_cleanup_error"] = str(exc)
        elapsed = time.monotonic() - started
        for data in costs.values():
            data["evaluation_fraction_of_total"] = data["evaluation_seconds"] / elapsed if elapsed else 0.0
        return SolverResult(
            status=status, reason=reason, run_id=run_id, iterations=current_iteration,
            state=final_state, last_trial_state=last_trial, committed=committed,
            restored=restored, history=history, costs=costs, evaluations=evaluations,
            provenance=provenance, elapsed_seconds=elapsed,
            rollback_errors=rollback_errors, error=error,
        )
