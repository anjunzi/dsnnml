"""Typed observation assembly, not evidence of correct dataset partitioning.

Trusted training adapters must supply standardized MSE and the pre-clipping
gradient L2 norm from that same epoch. No test metric or inferred gradient is
accepted. This format is NOT the prototype's unimplemented policy schema.
"""

from dataclasses import dataclass

from dsnnml.training.parameter_control import LearningRateControl, _real


@dataclass(frozen=True)
class ControlObservation:
    completed_epoch: int
    previous_train_mse: float
    train_mse: float
    previous_validation_mse: float
    validation_mse: float
    gradient_l2_before_clip: float
    learning_rate: float
    remaining_epochs: int
    remaining_seconds: float
    contract: str = "dsnnml-lr-observation-v1"


def build_control_observation(state, rows, *, gradient_l2_before_clip,
                              elapsed_seconds, total_seconds, run_status):
    """Validate two adjacent completed epochs and return immutable raw units.

    No policy vector order, scaling, reward or action mapping is implied here.
    Epochs remaining means scheduled weight updates, not global HPO reservation.
    """
    if not isinstance(state, LearningRateControl) or state.stopped or run_status != "running":
        raise ValueError("control observations require active training")
    if not isinstance(rows, (list, tuple)) or len(rows) != 2:
        raise ValueError("control observation requires exactly two epoch summaries")
    for row in rows:
        if (not isinstance(row, dict) or set(row) != {"epoch", "train_mse", "validation_mse"}
                or type(row["epoch"]) is not int or row["epoch"] < 1
                or any(not _real(row[key]) or row[key] < 0 for key in ("train_mse", "validation_mse"))):
            raise ValueError("invalid standardized train/validation MSE summary")
    previous, current = rows
    epoch = current["epoch"]
    if previous["epoch"] + 1 != epoch:
        raise ValueError("control observation epochs must be adjacent")
    # Reuse the established ownership/schedule gate without applying an action.
    state.decide(owner="controller", run_status=run_status, completed_epoch=epoch, proposed_lr=state.current)
    if not _real(gradient_l2_before_clip) or gradient_l2_before_clip < 0:
        raise ValueError("a finite nonnegative pre-clipping gradient norm is required")
    if (not _real(total_seconds) or total_seconds <= 0 or not _real(elapsed_seconds)
            or not 0 <= elapsed_seconds < total_seconds):
        raise ValueError("control observation requires remaining time budget")
    return ControlObservation(epoch, float(previous["train_mse"]), float(current["train_mse"]),
        float(previous["validation_mse"]), float(current["validation_mse"]),
        float(gradient_l2_before_clip), float(state.current), state.epochs - epoch,
        float(total_seconds - elapsed_seconds))
