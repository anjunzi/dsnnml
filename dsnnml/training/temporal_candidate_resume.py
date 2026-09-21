"""Pure, bounded complete-epoch validation for same-grid candidates."""

import hashlib
import json
import math

import torch


def cpu_copy(value):
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {key: cpu_copy(item) for key, item in value.items()}
    if isinstance(value, list):
        return [cpu_copy(item) for item in value]
    if isinstance(value, tuple):
        return tuple(cpu_copy(item) for item in value)
    return value


def parent_identity(parent, evidence):
    """Bind numerical parent weights and semantics, not its mutable file path."""
    descriptor = {"evidence": evidence, "basis": parent.basis_identity, "time_step": parent.time_step,
                  "points": parent.point_ids, "variables": parent.field_variables,
                  "sequence_length": parent.model.sequence_length, "config": vars(parent.model.network.config),
                  "pod_report": parent.pod_report}
    digest = hashlib.sha256(json.dumps(descriptor, sort_keys=True, allow_nan=False).encode("utf-8"))
    for name, value in sorted(parent.model.state_dict().items()):
        digest.update(json.dumps([name, list(value.shape)], separators=(",", ":")).encode("ascii"))
        digest.update(value.detach().cpu().numpy().astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def _same(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def _tensor(value, reference):
    return (isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.layout == torch.strided
            and value.dtype == reference.dtype and value.shape == reference.shape and torch.isfinite(value).all())


def validate_resume(payload, model, optimizer, context, train_count, device, *, check):
    """Reject mismatches before installing any weights, Adam or random state."""
    keys = {"schema", "context", "completed_epoch", "history", "best_epoch", "model_state_dict",
            "best_state_dict", "optimizer_state_dict", "torch_rng_state", "sampler_state", "cuda_rng_state"}
    if (not isinstance(payload, dict) or set(payload) != keys or payload["schema"] != "temporal-candidate-epoch-v1"
            or not _same(payload["context"], context)):
        raise ValueError("temporal candidate recovery identity/configuration mismatch")
    epoch, history, budget = payload["completed_epoch"], payload["history"], context["budget"]
    if type(epoch) is not int or not 1 <= epoch <= budget["epochs"] or not isinstance(history, list) or len(history) != epoch:
        raise ValueError("invalid temporal candidate completed epoch/history")
    sampler = torch.Generator().manual_seed(budget["seed"])
    for number, row in enumerate(history, 1):
        check("temporal_resume_history")
        if (not isinstance(row, dict) or set(row) != {"epoch", "train_loss", "val_loss"}
                or type(row["epoch"]) is not int or row["epoch"] != number
                or any(type(row[key]) not in (int, float) or not math.isfinite(row[key]) or row[key] < 0
                       for key in ("train_loss", "val_loss"))):
            raise ValueError("invalid temporal candidate loss history")
        torch.randperm(train_count, generator=sampler)
    best = min(range(epoch), key=lambda i: history[i]["val_loss"]) + 1
    if type(payload["best_epoch"]) is not int or payload["best_epoch"] != best:
        raise ValueError("temporal candidate best epoch mismatch")
    fixed, expected = dict(model.named_buffers()), model.state_dict()
    for key in ("model_state_dict", "best_state_dict"):
        state = payload[key]
        if not isinstance(state, dict) or set(state) != set(expected):
            raise ValueError("invalid temporal candidate model keys")
        for name, reference in expected.items():
            check("temporal_resume_tensor")
            if not _tensor(state[name], reference):
                raise ValueError("invalid temporal candidate model tensor")
            if name in fixed and not torch.equal(state[name], fixed[name].detach().cpu()):
                raise ValueError("temporal candidate recovery changed frozen POD or normalization")
            if best == epoch and not torch.equal(state[name], payload["model_state_dict"][name]):
                raise ValueError("temporal candidate final best state mismatch")
    saved, groups = payload["optimizer_state_dict"], optimizer.state_dict()["param_groups"]
    if not isinstance(saved, dict) or set(saved) != {"state", "param_groups"} or not _same(saved["param_groups"], groups):
        raise ValueError("invalid temporal candidate Adam settings")
    states, identifiers = saved["state"], groups[0]["params"]
    if not isinstance(states, dict) or set(states) != set(identifiers) or any(type(key) is not int for key in states):
        raise ValueError("incomplete temporal candidate Adam state")
    steps = epoch * math.ceil(train_count / budget["batch_size"])
    for identifier, parameter in zip(identifiers, model.network.parameters()):
        state = states[identifier]
        if not isinstance(state, dict) or set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("invalid temporal candidate Adam moments")
        for name in ("exp_avg", "exp_avg_sq"):
            if not _tensor(state[name], parameter) or (name == "exp_avg_sq" and (state[name] < 0).any()):
                raise ValueError("invalid temporal candidate Adam moment tensor")
        if not _tensor(state["step"], torch.tensor(0.)) or state["step"].item() != steps:
            raise ValueError("invalid temporal candidate Adam step")
    for name in ("torch_rng_state", "sampler_state"):
        if not _tensor(payload[name], torch.get_rng_state()):
            raise ValueError("invalid temporal candidate CPU random state")
        torch.Generator().set_state(payload[name])
    if not torch.equal(payload["sampler_state"], sampler.get_state()):
        raise ValueError("temporal candidate sampler disagrees with completed epochs")
    if device.type == "cuda":
        if not _tensor(payload["cuda_rng_state"], torch.cuda.get_rng_state(device)):
            raise ValueError("invalid temporal candidate CUDA random state")
        torch.Generator(device=device).set_state(payload["cuda_rng_state"])
    elif payload["cuda_rng_state"] is not None:
        raise ValueError("CPU temporal candidate cannot restore CUDA state")
