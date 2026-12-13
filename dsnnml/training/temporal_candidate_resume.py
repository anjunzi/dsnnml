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
    from dsnnml.domain.temporal_design import model_temporal_definitions

    definitions = model_temporal_definitions(parent.model)
    if definitions:
        descriptor["component_definitions"] = definitions
    digest = hashlib.sha256(json.dumps(descriptor, sort_keys=True, allow_nan=False).encode("utf-8"))
    for name, value in sorted(parent.model.state_dict().items()):
        digest.update(json.dumps([name, list(value.shape)], separators=(",", ":")).encode("ascii"))
        digest.update(value.detach().cpu().numpy().astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def _same(a, b):
    return json.dumps(a, sort_keys=True, allow_nan=False) == json.dumps(b, sort_keys=True, allow_nan=False)


def validate_batch_options(interval, device, on_batch, on_epoch):
    if type(interval) is not int or interval < 0:
        raise ValueError("invalid temporal checkpoint batch interval")
    if interval and (device.type != "cpu" or not callable(on_batch) or not callable(on_epoch)):
        raise ValueError("temporal batch checkpoints require CPU and batch/epoch persistence callbacks")
    if on_batch is not None and not interval:
        raise ValueError("temporal batch callback requires a positive interval")


def capture_resume(kind, context, model, optimizer, generator, history, best_epoch, best_state,
                   *, interval=0, progress=None, cuda_state=None, schema=None):
    value = {"schema": f"temporal-{kind}-{'batch' if interval else 'epoch'}-v1", "context": context,
             "completed_epoch": len(history), "history": history, "best_epoch": best_epoch,
             "model_state_dict": model.state_dict(), "best_state_dict": best_state,
             "optimizer_state_dict": optimizer.state_dict(), "torch_rng_state": torch.get_rng_state(),
             "sampler_state": generator.get_state(), "cuda_rng_state": cuda_state}
    if schema is not None:
        value["schema"] = schema
    if interval:
        value.update(checkpoint_interval_batches=interval, batch_progress=progress,
                     completed_batches=math.ceil(progress["cursor"] / context["budget"]["batch_size"]) if progress else 0)
    return cpu_copy(value)


def _tensor(value, reference):
    return (isinstance(value, torch.Tensor) and value.device.type == "cpu" and value.layout == torch.strided
            and value.dtype == reference.dtype and value.shape == reference.shape and torch.isfinite(value).all())


def validate_resume(payload, model, optimizer, context, train_count, device, *, check,
                    expected_schema="temporal-candidate-epoch-v1", parameters=None, batch_interval=0,
                    cpu_observation=False):
    """Reject mismatches before installing any weights, Adam or random state."""
    keys = {"schema", "context", "completed_epoch", "history", "best_epoch", "model_state_dict",
            "best_state_dict", "optimizer_state_dict", "torch_rng_state", "sampler_state", "cuda_rng_state"}
    if type(batch_interval) is not int or batch_interval < 0:
        raise ValueError("invalid temporal checkpoint batch interval")
    if batch_interval:
        if device.type != "cpu" or expected_schema not in {
                "temporal-candidate-epoch-v1", "temporal-ordinary-epoch-v1", "joint-candidate-epoch-v1",
                "joint-temporal-progress-v1", "cnn-temporal-epoch-v1"}:
            raise ValueError("temporal batch recovery requires an explicitly supported CPU contract")
        expected_schema = ("joint-temporal-batch-progress-v1" if expected_schema == "joint-temporal-progress-v1"
                           else expected_schema.replace("-epoch-", "-batch-"))
        keys |= {"checkpoint_interval_batches", "completed_batches", "batch_progress"}
    if (not isinstance(payload, dict) or set(payload) != keys or payload["schema"] != expected_schema
            or not _same(payload["context"], context)):
        raise ValueError("temporal candidate recovery identity/configuration mismatch")
    epoch, history, budget = payload["completed_epoch"], payload["history"], context["budget"]
    partial = 0
    if batch_interval:
        from dsnnml.training.cnn_batch_progress import validate_progress

        if (type(payload["checkpoint_interval_batches"]) is not int
                or payload["checkpoint_interval_batches"] != batch_interval):
            raise ValueError("temporal checkpoint batch interval changed")
        partial = validate_progress(payload["batch_progress"], count=train_count, batch_size=budget["batch_size"],
                                    completed_batches=payload["completed_batches"], generator_state=payload["sampler_state"])
    if (type(epoch) is not int or not (0 if partial else 1) <= epoch <= budget["epochs"]
            or (partial and epoch == budget["epochs"]) or not isinstance(history, list) or len(history) != epoch):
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
    if partial:
        if not torch.equal(payload["batch_progress"]["permutation_rng_state"], sampler.get_state()):
            raise ValueError("temporal partial window order starts from wrong epoch")
        torch.randperm(train_count, generator=sampler)
    best = min(range(epoch), key=lambda i: history[i]["val_loss"]) + 1 if epoch else 0
    if type(payload["best_epoch"]) is not int or payload["best_epoch"] != best:
        raise ValueError("temporal candidate best epoch mismatch")
    fixed, expected = dict(model.named_buffers()), model.state_dict()
    for key in ("model_state_dict", "best_state_dict"):
        state = payload[key]
        if key == "best_state_dict" and not epoch:
            if state is not None:
                raise ValueError("temporal first partial epoch cannot have best weights")
            continue
        if not isinstance(state, dict) or set(state) != set(expected):
            raise ValueError("invalid temporal candidate model keys")
        for name, reference in expected.items():
            check("temporal_resume_tensor")
            if not _tensor(state[name], reference):
                raise ValueError("invalid temporal candidate model tensor")
            if name in fixed and not torch.equal(state[name], fixed[name].detach().cpu()):
                raise ValueError("temporal candidate recovery changed frozen POD or normalization")
            if best == epoch and not partial and not torch.equal(state[name], payload["model_state_dict"][name]):
                raise ValueError("temporal candidate final best state mismatch")
    saved, groups = payload["optimizer_state_dict"], optimizer.state_dict()["param_groups"]
    if not isinstance(saved, dict) or set(saved) != {"state", "param_groups"} or not _same(saved["param_groups"], groups):
        raise ValueError("invalid temporal candidate Adam settings")
    states, identifiers = saved["state"], groups[0]["params"]
    if not isinstance(states, dict) or set(states) != set(identifiers) or any(type(key) is not int for key in states):
        raise ValueError("incomplete temporal candidate Adam state")
    steps = epoch * math.ceil(train_count / budget["batch_size"]) + partial
    parameters = list(model.network.parameters() if parameters is None else parameters)
    if len(parameters) != len(identifiers):
        raise ValueError("temporal recovery optimizer parameter count mismatch")
    for identifier, parameter in zip(identifiers, parameters):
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
        if cpu_observation:
            # Only the isolated, GPU-hidden observer may check the pinned
            # PyTorch 2.4 CUDA state layout without instantiating a generator.
            if (expected_schema != "cnn-temporal-epoch-v1" or next(model.network.parameters()).is_cuda
                    or not _tensor(payload["cuda_rng_state"], torch.empty(16, dtype=torch.uint8))):
                raise ValueError("invalid observed CNN temporal CUDA random state")
            return
        if not _tensor(payload["cuda_rng_state"], torch.cuda.get_rng_state(device)):
            raise ValueError("invalid temporal candidate CUDA random state")
        torch.Generator(device=device).set_state(payload["cuda_rng_state"])
    elif payload["cuda_rng_state"] is not None:
        raise ValueError("CPU temporal candidate cannot restore CUDA state")
