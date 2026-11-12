"""Replay controlled CNN epoch rates without inference or resource mutation."""

from dsnnml.training.control_checkpoint import restore_control_training_state
from dsnnml.training.parameter_control import _real


def validate_control_history(payload, initial, identity):
    """Require every recorded transition to agree with the terminal snapshot.

    Evidence is already provenance-checked by the caller. Replay establishes
    internal consistency, not proof that an ONNX policy produced these rates.
    """
    restored = restore_control_training_state(payload, initial, identity)
    rows = payload.get("history")
    if not isinstance(rows, list) or len(rows) != payload["completed_epoch"]:
        raise ValueError("incomplete controlled CNN history")
    state = initial
    for epoch, row in enumerate(rows, 1):
        if (not isinstance(row, dict) or set(row) != {
                "epoch", "train_loss", "val_loss", "lr", "lr_next", "control_outcome"}
                or type(row["epoch"]) is not int or row["epoch"] != epoch
                or any(not _real(row[key]) or row[key] < 0 for key in ("train_loss", "val_loss"))
                or not _real(row["lr"]) or row["lr"] != state.current
                or not _real(row["lr_next"])):
            raise ValueError("invalid controlled CNN history")
        due = (initial.warmup + initial.interval <= epoch < initial.epochs
               and (epoch - initial.warmup) % initial.interval == 0)
        if due:
            proposal = row["lr_next"] if row["control_outcome"] == "accepted" else None
            state, outcome = state.decide(owner="controller", run_status="running",
                                          completed_epoch=epoch, proposed_lr=proposal)
        else:
            outcome = "not_due"
        if row["control_outcome"] != outcome or row["lr_next"] != state.current:
            raise ValueError("controlled CNN history transition differs")
        if state.stopped:
            raise ValueError("stopped controlled CNN cannot resume")
    if state != restored:
        raise ValueError("controlled CNN history differs from snapshot")
    return restored
