"""Pure learning-rate arbitration; not a policy loader or optimizer adapter.

Callers must separately verify fixed policy identity/qualification and persist
decisions with the training checkpoint before applying a returned value.
"""

import math
from dataclasses import dataclass, replace


def _real(value):
    if type(value) not in (int, float):
        return False
    try:
        return math.isfinite(value)
    except OverflowError:
        # Python integers need not fit a float; invalid proposals still follow
        # the explicit fallback rather than escaping as a conversion failure.
        return False


@dataclass(frozen=True)
class LearningRateControl:
    epochs: int
    warmup: int
    interval: int
    minimum: float
    maximum: float
    current: float
    fallback: str = "stop"
    scheduler: str = "none"
    hpo_initializes: bool = False
    handoff: bool = False
    last_epoch: int = 0
    stopped: bool = False

    def __post_init__(self):
        if any(type(v) is not int or v < 1 for v in (self.epochs, self.warmup, self.interval)):
            raise ValueError("epochs, warmup and interval must be positive integers")
        if self.warmup + self.interval >= self.epochs:
            raise ValueError("control schedule must leave subsequent weight updates")
        if (not all(_real(v) for v in (self.minimum, self.maximum, self.current))
                or not 0 < self.minimum < self.maximum or not self.minimum <= self.current <= self.maximum):
            raise ValueError("learning rate and bounds must be finite positive in-range values")
        if self.fallback not in ("stop", "hold_last") or self.scheduler != "none":
            raise ValueError("controller requires a unique owner and explicit fallback")
        if any(type(v) is not bool for v in (self.hpo_initializes, self.handoff, self.stopped)):
            raise ValueError("control flags must be booleans")
        if self.hpo_initializes != self.handoff:
            raise ValueError("HPO initialization requires explicit controller handoff")
        if (type(self.last_epoch) is not int or self.last_epoch < 0 or self.last_epoch >= self.epochs
                or self.last_epoch and (self.last_epoch < self.warmup + self.interval
                                       or (self.last_epoch - self.warmup) % self.interval)):
            raise ValueError("last decision must be a scheduled nonterminal epoch")

    def decide(self, *, owner, run_status, completed_epoch, proposed_lr):
        """Return (new immutable state, outcome), without changing an optimizer.

        Only a running candidate's epoch boundary is eligible. Rejected actions
        consume their decision boundary: do not retry an invalid action as new.
        Duplicate/late boundaries are errors; replay belongs to checkpoint IO.
        """
        if self.stopped or run_status != "running":
            raise ValueError("terminal or nonrunning training cannot accept control actions")
        if owner != "controller":
            raise ValueError("learning-rate control ownership conflict")
        if (type(completed_epoch) is not int or completed_epoch <= self.last_epoch
                or completed_epoch < self.warmup + self.interval or completed_epoch >= self.epochs
                or (completed_epoch - self.warmup) % self.interval):
            raise ValueError("action is outside a new scheduled nonterminal epoch")
        if not _real(proposed_lr) or not self.minimum <= proposed_lr <= self.maximum:
            stopped = self.fallback == "stop"
            return replace(self, last_epoch=completed_epoch, stopped=stopped), "stop" if stopped else "hold_last"
        return replace(self, current=float(proposed_lr), last_epoch=completed_epoch), "accepted"
