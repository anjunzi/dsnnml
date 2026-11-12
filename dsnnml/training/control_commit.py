"""Single-owner safe-point commit; no production training adapter yet.

The owner must stop all weight updates while calling commit. The injected save
must synchronously commit the ENTIRE payload via the existing checkpoint store.
Any uncertain save fences this object; only authoritative restore can continue.
"""

from copy import deepcopy

from dsnnml.training.control_checkpoint import (
    _identity,
    encode_control_checkpoint,
    restore_control_training_state,
)
from dsnnml.training.control_decision import evaluate_control_decision
from dsnnml.training.parameter_control import _real


class ControlCommitter:
    @classmethod
    def from_checkpoint(cls, optimizer, checkpoint, initial, identity):
        """Rebuild from a trusted, model-validated checkpoint, never old memory.

        Caller owns a fresh optimizer and has validated/restored model tensors
        and Run lineage. If optimizer loading fails, discard that optimizer.
        """
        state = restore_control_training_state(checkpoint, initial, identity)
        optimizer.load_state_dict(deepcopy(checkpoint["optimizer_state_dict"]))
        return cls(optimizer, state, initial, identity)

    def __init__(self, optimizer, state, initial, identity):
        import torch

        if not isinstance(optimizer, torch.optim.Optimizer):
            raise ValueError("control commit requires a torch optimizer")
        self._optimizer = optimizer
        self._state, self._initial = state, initial
        self._identity = _identity(identity)
        self._fenced = False

    @property
    def state(self):
        if self._fenced:
            raise RuntimeError("control commit is fenced; restore authoritative checkpoint")
        return self._state

    def save_progress(self, checkpoint, save, *, cancellation_token=None):
        """Persist a non-decision safe point with the current control state.

        Warmup, between-decision and final epochs all need resumable control
        state. The codec rejects a missing mandatory decision. This does not
        evaluate a policy or change lr; callers still own model validation.
        """
        state = self.state
        if state.stopped:
            raise ValueError("stopped control cannot advance training progress")
        if not callable(save) or not isinstance(checkpoint, dict):
            raise ValueError("control commit requires complete payload and save callback")
        groups = self._optimizer.param_groups
        if (not 1 <= len(groups) <= 64 or any(not _real(group.get("lr")) or group["lr"] != state.current
                                             for group in groups)):
            raise ValueError("live optimizer differs from control state")
        snapshot = encode_control_checkpoint(state, self._initial, self._identity,
                                             completed_epoch=checkpoint.get("completed_epoch"))
        payload = deepcopy(checkpoint)
        payload["optimizer_state_dict"] = deepcopy(self._optimizer.state_dict())
        payload["control_snapshot"] = snapshot.decode("utf-8")
        # This generation makes no decision; never relabel caller-supplied audit.
        payload["control_decision"] = None
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("control_before_save")
        self._fenced = True
        save(payload)
        self._fenced = False

    def commit(self, observation, policy, checkpoint, save, *, cancellation_token=None):
        state = self.state
        if not callable(save) or not isinstance(checkpoint, dict):
            raise ValueError("control commit requires complete payload and save callback")
        if (type(checkpoint.get("completed_epoch")) is not int
                or checkpoint["completed_epoch"] != observation.completed_epoch):
            raise ValueError("checkpoint epoch differs from control observation")
        groups = self._optimizer.param_groups
        if (not 1 <= len(groups) <= 64 or any(not _real(group.get("lr")) or group["lr"] != state.current
                                             for group in groups)):
            raise ValueError("live optimizer differs from control state")
        updated, record = evaluate_control_decision(state, observation, policy, self._identity,
            run_status="running", cancellation_token=cancellation_token)
        snapshot = encode_control_checkpoint(updated, self._initial, self._identity,
                                             completed_epoch=observation.completed_epoch)
        payload = deepcopy(checkpoint)
        payload["optimizer_state_dict"] = deepcopy(self._optimizer.state_dict())
        for group in payload["optimizer_state_dict"]["param_groups"]:
            group["lr"] = updated.current
        # Python 3.8 / current Torch weights_only rejects pickle's bytes codec.
        # Keep the checkpoint primitive-only; standalone codec remains UTF-8.
        payload["control_snapshot"] = snapshot.decode("utf-8")
        payload["control_decision"] = deepcopy(record)
        if cancellation_token is not None:
            cancellation_token.raise_if_requested("control_before_save")
        # Once save starts, even a raised exception may follow a durable commit.
        # Do not run cancel checks between durable save and the in-memory update.
        self._fenced = True
        save(payload)
        for group in groups:
            group["lr"] = updated.current
        self._state = updated
        self._fenced = False
        return updated, {**record, "applied": True}
