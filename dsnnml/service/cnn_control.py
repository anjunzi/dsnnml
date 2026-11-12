"""Internal CNN safe-point adapter, not HTTP admission or policy qualification.

The trusted caller supplies a qualified fixed policy and an authoritative
remaining-seconds callback. The callback's budget must survive failed attempts;
this adapter never creates or resets a training time budget.
"""

import math
import re
from dataclasses import asdict, dataclass

from dsnnml.service.cnn_control_plan import architecture_sha256, validate_control_scope
from dsnnml.training.control_commit import ControlCommitter
from dsnnml.training.control_observation import build_control_observation
from dsnnml.training.control_policy import FixedLearningRatePolicy
from dsnnml.training.parameter_control import LearningRateControl, _real


def create_qualified_cnn_control(context, plan, registry, qualifications):
    """Assemble inside the supervised worker, not in an HTTP/parent process.

    Registry and qualification paths are service-owned configuration. The caller
    must already bind this request/plan to its reserved budget and pass the private
    worker countdown in context. This function does not grant process admission,
    settle budget, or start training. Approval flags in request metadata are ignored.
    """
    from dsnnml.service.cnn_control_plan import read_control_plan
    from dsnnml.service.cnn_control_qualification import (
        MaintainerControlQualifications,
        inspect_qualified_control_policy,
    )
    from dsnnml.service.cnn_control_registry import CNNControlRegistry
    from dsnnml.service.cnn_execution import _parameters

    if type(registry) is not CNNControlRegistry or type(qualifications) is not MaintainerControlQualifications:
        raise TypeError("CNN control requires service-owned registry and qualifications")
    value = read_control_plan(plan)
    initial = LearningRateControl(**value["initial"])
    parameters = _parameters(context)
    metadata = context.runtime.metadata
    source = metadata.get("resume_source_run_id") or ""
    origin = context.runtime.run_id
    binding = None
    if source:
        from dsnnml.service.order_repository import ProductionOrderRepository

        origin = metadata.get("control_origin_run_id")
        pin = metadata.get("control_source_manifest_sha256")
        if (type(origin) is not str or not ProductionOrderRepository._valid_id(origin)
                or origin == context.runtime.run_id or type(pin) is not str
                or re.fullmatch("[0-9a-f]{64}", pin) is None):
            raise ValueError("CNN control retry requires authoritative origin and pinned parent")
        binding = CNNControlResumeBinding(context.runtime.run_id, source)
    elif "control_origin_run_id" in metadata or "control_source_manifest_sha256" in metadata:
        raise ValueError("CNN control root cannot override control identity")
    validate_control_scope(context, parameters, initial, resume_source_run_id=source)
    if parameters != value["parameters"]:
        raise ValueError("CNN control request differs from plan")
    remaining = getattr(context, "remaining_budget", None)
    if not callable(remaining):
        raise ValueError("CNN control requires a private worker budget callback")

    def check_budget():
        token = getattr(context, "cancellation_token", None)
        if token is not None:
            token.raise_if_requested("cnn_control_assembly")
        seconds = remaining()
        if not _real(seconds) or seconds <= 0:
            raise TimeoutError("CNN controller assembly budget exhausted or invalid")
        return seconds

    check_budget()
    registered = inspect_qualified_control_policy(registry, qualifications, plan)
    check_budget()
    reference = value["policy_reference"]
    identity = {"run_id": origin, "node_id": context.node_id,
                "candidate_id": origin,
                **{key: reference[key] for key in ("policy_id", "policy_version", "policy_sha256")}}
    policy = FixedLearningRatePolicy(registered["policy_bytes"], identity,
        target_component=context.component, target_architecture_sha256=reference["architecture_sha256"],
        initial_control=initial)
    # Loading can take time; a pre-load approval observation is not sticky trust.
    qualifications.inspect(plan)
    check_budget()
    parameters = _parameters(context)
    if parameters != value["parameters"]:
        raise ValueError("CNN control request changed during assembly")
    session = CNNControlSession(initial, policy, remaining, resume_binding=binding)
    session.validate_context(context, parameters)
    session.check_budget()
    return session


def execute_qualified_cnn_control(context, *, plan, registry, qualifications):
    """Internal runner target; register only after trusted execution admission.

    Use service-owned arguments (for example a FunctionNodeRunner partial), not
    caller metadata. The existing CNN executor owns data checks and training.
    """
    from dsnnml.service.cnn_execution import execute_cnn_field

    session = create_qualified_cnn_control(context, plan, registry, qualifications)
    return execute_cnn_field(context, _controller=session)


@dataclass(frozen=True)
class CNNControlResumeBinding:
    """Trusted adapter routing, not source evidence or a public request field."""

    execution_run_id: str
    source_run_id: str

    def __post_init__(self):
        from dsnnml.service.order_repository import ProductionOrderRepository

        if (any(type(value) is not str or not ProductionOrderRepository._valid_id(value)
                for value in (self.execution_run_id, self.source_run_id))
                or self.execution_run_id == self.source_run_id):
            raise ValueError("invalid CNN control resume routing")


class CNNControlSession:
    def __init__(self, initial, policy, remaining_seconds, *, resume_binding=None):
        if (type(initial) is not LearningRateControl or initial.last_epoch or initial.stopped
                or type(policy) is not FixedLearningRatePolicy or not callable(remaining_seconds)):
            raise ValueError("CNN control requires initial plan, fixed policy and budget owner")
        policy.validate_state(initial)
        self.initial, self.policy = initial, policy
        self.identity = policy.identity
        if resume_binding is not None and (type(resume_binding) is not CNNControlResumeBinding
                or resume_binding.execution_run_id == self.identity["run_id"]):
            raise ValueError("CNN control resume requires a distinct bound execution Run")
        self._resume_binding = resume_binding
        self._remaining_seconds = remaining_seconds
        self._committer = None
        self._gradient = None

    def validate_context(self, context, parameters):
        runtime = context.runtime
        try:
            validate_control_scope(context, parameters, self.initial,
                resume_source_run_id=self._resume_binding.source_run_id if self._resume_binding else "")
        except ValueError:
            raise ValueError("unsupported CNN control context; requires same-run independent CPU epochs") from None
        expected_run = self._resume_binding.execution_run_id if self._resume_binding else self.identity["run_id"]
        if (expected_run != runtime.run_id or self.identity["node_id"] != context.node_id):
            raise ValueError("unsupported CNN control context; requires same-run independent CPU epochs")
        self.policy.validate_target(context.component, architecture_sha256(parameters))

    @property
    def fingerprint(self):
        return {"initial": asdict(self.initial), "identity": dict(self.identity),
                "contract": "cnn-controlled-epoch-v1"}

    def attach(self, optimizer, checkpoint):
        if self._committer is not None:
            raise ValueError("CNN control session is single-use; rebuild after interruption")
        if self._resume_binding is not None and checkpoint is None:
            raise ValueError("CNN control resume requires a verified checkpoint; fresh fallback is forbidden")
        self._committer = (ControlCommitter(optimizer, self.initial, self.initial, self.identity)
            if checkpoint is None else ControlCommitter.from_checkpoint(optimizer, checkpoint, self.initial, self.identity))

    def check_budget(self):
        """Cooperative check against caller-owned, never locally reset budget."""
        remaining = self._remaining_seconds()
        if not _real(remaining) or remaining <= 0:
            raise TimeoutError("CNN controller training budget exhausted or invalid")
        return remaining

    def capture_gradient(self, model):
        """Read the last training batch's pre-clipping L2, without modifying grads."""
        norms = []
        for parameter in model.parameters():
            if not parameter.requires_grad:
                continue
            gradient = parameter.grad
            if gradient is None or gradient.is_sparse or gradient.device.type != "cpu":
                raise ValueError("CNN controller requires complete dense CPU gradients")
            value = float(gradient.detach().double().norm(2))
            if not math.isfinite(value):
                raise ValueError("nonfinite CNN control gradient")
            norms.append(value)
        if not norms:
            raise ValueError("CNN controller gradient is missing")
        self._gradient = math.hypot(*norms)
        if not math.isfinite(self._gradient):
            raise ValueError("nonfinite CNN control gradient norm")

    def save_progress(self, payload, save, history, *, token=None, new_epoch=False):
        if self._committer is None:
            raise ValueError("CNN controller optimizer is not attached")
        state = self._committer.state
        epoch = payload["completed_epoch"]
        due = (new_epoch and self.initial.warmup + self.initial.interval <= epoch < self.initial.epochs
               and (epoch - self.initial.warmup) % self.initial.interval == 0)
        if not due:
            self._committer.save_progress(payload, save, cancellation_token=token)
            if new_epoch:
                self._gradient = None
            return
        remaining = self.check_budget()
        rows = [{"epoch": row["epoch"], "train_mse": row["train_loss"], "validation_mse": row["val_loss"]}
                for row in history[-2:]]
        observation = build_control_observation(state, rows, gradient_l2_before_clip=self._gradient,
            elapsed_seconds=0, total_seconds=remaining, run_status="running")
        def save_decision(candidate):
            decision = candidate["control_decision"]
            candidate["history"][-1].update(lr_next=decision["after"]["current"],
                                            control_outcome=decision["outcome"])
            save(candidate)
        updated, decision = self._committer.commit(observation, self.policy, payload, save_decision,
                                                   cancellation_token=token)
        history[-1].update(lr_next=updated.current, control_outcome=decision["outcome"])
        self._gradient = None
        if updated.stopped:
            raise RuntimeError("CNN controller requested stop; checkpoint retained, no model publication")
