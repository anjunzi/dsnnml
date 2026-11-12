"""Internal trusted-callable orchestration, not qualified policy inference.

No optimizer writes or persistence occur. Fixed ONNX policies verify artifact
identity and configuration; generic callables remain trusted internal helpers.
"""

from dataclasses import asdict

from dsnnml.domain.cancellation import CancellationRequested
from dsnnml.training.control_checkpoint import _identity
from dsnnml.training.control_observation import ControlObservation, build_control_observation
from dsnnml.training.hpo import _budget_check
from dsnnml.training.parameter_control import _real


def evaluate_control_decision(state, observation, policy, identity, *, run_status, cancellation_token=None):
    """Return new immutable control state and JSON-safe decision evidence.

    The trusted callable receives an immutable observation and returns an
    absolute scalar learning rate. No implicit clipping or SAC action mapping.
    """
    bound = _identity(identity)
    from dsnnml.training.control_policy import FixedLearningRatePolicy

    if isinstance(policy, FixedLearningRatePolicy):
        if policy.identity != bound:
            raise ValueError("loaded control policy identity differs from decision identity")
        policy.validate_state(state)
    if not callable(policy) or type(observation) is not ControlObservation:
        raise ValueError("policy callable and typed observation required")
    if type(observation.completed_epoch) is not int:
        raise ValueError("invalid observation epoch")
    canonical = build_control_observation(state, [
        {"epoch": observation.completed_epoch - 1, "train_mse": observation.previous_train_mse,
         "validation_mse": observation.previous_validation_mse},
        {"epoch": observation.completed_epoch, "train_mse": observation.train_mse,
         "validation_mse": observation.validation_mse}],
        gradient_l2_before_clip=observation.gradient_l2_before_clip, elapsed_seconds=0,
        total_seconds=observation.remaining_seconds, run_status=run_status)
    if (canonical != observation or type(observation.remaining_epochs) is not int
            or not _real(observation.learning_rate)):
        raise ValueError("observation differs from current control state")
    check = _budget_check(observation.remaining_seconds, cancellation_token)
    check()
    failure = None
    try:
        proposed = policy(canonical)
    except (CancellationRequested, TimeoutError):
        raise
    except Exception as error:
        proposed = None
        failure = type(error).__name__[:128]
    check()
    updated, outcome = state.decide(owner="controller", run_status=run_status,
        completed_epoch=observation.completed_epoch, proposed_lr=proposed)
    record = {"schema_version": "1.0", "identity": bound, "observation": asdict(canonical),
        "before": asdict(state), "after": asdict(updated), "outcome": outcome,
        "proposed_lr": float(proposed) if _real(proposed) else None,
        "reason": "policy_error" if failure else "accepted" if outcome == "accepted" else "invalid_action",
        "policy_error_type": failure, "applied": False}
    check()
    return updated, record
