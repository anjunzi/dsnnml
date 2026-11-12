"""Read-only CNN control planning. A compatible plan is NEVER execution authority.

Accepts an existing node context, not a request to create a Run. Does not read
policy files, load ONNX, register policies, reserve budgets or start training.
Policy declarations remain untrusted until the later qualification gate.
"""

import hashlib
import json
import re
from dataclasses import asdict, dataclass
from types import SimpleNamespace

from dsnnml.training.parameter_control import LearningRateControl


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, separators=(",", ":"),
                                     allow_nan=False).encode("utf-8")).hexdigest()


def architecture_sha256(parameters):
    """Bind the resolved CNN recipe's architecture, IO names and grid shape."""
    keys = {"component_definition", "channels", "kernel_size", "input_variables", "output_variables",
            "grid_length", "grid_height", "grid_width", "grid_depth"}
    return _digest({key: parameters[key] for key in keys if key in parameters})


class ControlPlanError(ValueError):
    """Stable internal reason code; no public HTTP error contract yet."""

    def __init__(self, code):
        self.code = code
        super().__init__(code)


def validate_control_scope(context, parameters, initial, *, resume_source_run_id=""):
    """Shared scope; only trusted adapter routing may supply an expected source.

    Ordinary planning supplies none and still rejects cross-Run metadata.
    Identity/evidence and execution routing are independently checked by callers.
    """
    runtime = context.runtime
    if (runtime is None or runtime.device != "cpu" or context.component != "CNNFieldEncoder"
            or parameters.get("checkpoint_interval_batches", 0) or "incremental" in parameters
            or "hpo" in parameters or runtime.metadata.get("execution_shape") == "cnn_temporal_v1"
            or (runtime.metadata.get("resume_source_run_id") or "") != resume_source_run_id
            or "onnx_initialization_order" in runtime.metadata
            or initial.epochs != parameters["epochs"] or initial.current != parameters["lr"]
            or initial.hpo_initializes):
        raise ControlPlanError("unsupported_control_scope")


@dataclass(frozen=True)
class CNNControlPlan:
    """Only immutable strings/tuples escape; caller mutation cannot alter the plan."""

    canonical_json: str
    sha256: str

    @property
    def training_ready(self):
        return False

    @property
    def pending_gates(self):
        return ("policy_bytes_and_qualification", "isolated_policy_preflight",
                "persistent_budget_reservation", "public_execution_admission")


def plan_cnn_control(context, control, policy_reference, *, budget_id):
    """Validate configuration and freeze identity, without verifying declared bytes.

    `control` is closed: warmup/interval/minimum/maximum and optional fallback.
    Epochs and initial LR come exclusively from the executor's CNN resolver.
    Budget ID binds intent only, and is not evidence of a budget reservation.
    """
    required = {"warmup", "interval", "minimum", "maximum"}
    if type(control) is not dict or not required <= control.keys() or control.keys() - required - {"fallback"}:
        raise ControlPlanError("invalid_control_fields")
    if type(budget_id) is not str or not budget_id.strip() or budget_id != budget_id.strip() or len(budget_id) > 128:
        raise ControlPlanError("invalid_budget_identity")
    from dsnnml.service.cnn_execution import _parameters

    # Use the actual executor's resolver rather than duplicating its defaults,
    # custom architecture, geometry and variable normalization rules.
    try:
        parameters = _parameters(SimpleNamespace(parameters=context.parameters))
    except (ValueError, TypeError, KeyError, OverflowError):
        raise ControlPlanError("invalid_cnn_parameters") from None
    try:
        initial = LearningRateControl(epochs=parameters["epochs"], current=parameters["lr"], **control)
    except (ValueError, TypeError, OverflowError):
        raise ControlPlanError("invalid_control_values") from None
    validate_control_scope(context, parameters, initial)
    validate_policy_reference(policy_reference)
    if (policy_reference["target_component"] != context.component
            or policy_reference["architecture_sha256"] != architecture_sha256(parameters)
            or policy_reference["initial_sha256"] != _digest(asdict(initial))):
        raise ControlPlanError("policy_target_mismatch")
    payload = {"contract": "cnn-control-readonly-plan-v1", "parameters": parameters,
               "initial": asdict(initial), "policy_reference": dict(policy_reference), "budget_id": budget_id}
    canonical = json.dumps(payload, sort_keys=True, separators=(",", ":"), allow_nan=False)
    return CNNControlPlan(canonical, hashlib.sha256(canonical.encode("utf-8")).hexdigest())


def validate_policy_reference(reference):
    """Shared closed identity schema; a valid reference is not qualification."""
    fields = {"policy_id", "policy_version", "policy_sha256", "target_component",
              "architecture_sha256", "initial_sha256", "qualification_version"}
    if type(reference) is not dict or reference.keys() != fields:
        raise ControlPlanError("invalid_policy_fields")
    for key, value in reference.items():
        if type(value) is not str or not value.strip() or value != value.strip() or len(value) > 128:
            raise ControlPlanError("invalid_policy_identity")
        if key.endswith("sha256") and re.fullmatch("[0-9a-f]{64}", value) is None:
            raise ControlPlanError("invalid_policy_identity")


def read_control_plan(plan):
    """Revalidate an internal plan after serialization; digest alone is not trust.

    Reconstructs only a static CPU scope, never a Run or execution permission.
    All initial-state flags and resolved defaults must match the planner output.
    """
    if (type(plan) is not CNNControlPlan or type(plan.canonical_json) is not str
            or len(plan.canonical_json.encode("utf-8")) > 256 * 1024
            or hashlib.sha256(plan.canonical_json.encode("utf-8")).hexdigest() != plan.sha256):
        raise ControlPlanError("invalid_plan_identity")
    try:
        value = json.loads(plan.canonical_json)
        if type(value) is not dict or value.keys() != {
                "contract", "parameters", "initial", "policy_reference", "budget_id"}:
            raise ValueError("fields")
        initial = value["initial"]
        control = {key: initial[key] for key in ("warmup", "interval", "minimum", "maximum", "fallback")}
        context = SimpleNamespace(component="CNNFieldEncoder", parameters=value["parameters"],
                                  runtime=SimpleNamespace(device="cpu", metadata={}))
        rebuilt = plan_cnn_control(context, control, value["policy_reference"], budget_id=value["budget_id"])
        # Exact canonical comparison also rejects duplicate JSON fields,
        # nonfinite numbers, extra state flags and noncanonical aliases.
        if rebuilt != plan:
            raise ValueError("noncanonical plan")
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError, RecursionError):
        raise ControlPlanError("invalid_plan_content") from None
    return value
