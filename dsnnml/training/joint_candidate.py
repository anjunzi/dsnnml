"""Internal CPU inherited Joint learning with owned epoch/batch recovery.

Callers must supply a strictly validated owned parent, freeze its recipe and
pin input data. This module neither admits jobs nor publishes final artifacts.
Checkpoint callbacks receive detached copies; persistence/Run ownership belongs
to the service. Ordinary Joint progress is deliberately not accepted here.
"""

import math
import re
from copy import deepcopy
from dataclasses import dataclass

import numpy as np
import torch

from dsnnml.models.joint_temporal import JointTemporalField
from dsnnml.training.cnn_batch_progress import start_epoch
from dsnnml.training.joint_candidate_identity import (
    FROZEN_NORMALIZATION,
    validate_joint_candidate_data,
)
from dsnnml.training.temporal_candidate_resume import (
    capture_resume,
    cpu_copy,
    parent_identity,
    validate_batch_options,
    validate_resume,
)

SCHEMA = "joint-candidate-epoch-v1"
NORMALIZATION = FROZEN_NORMALIZATION


@dataclass(frozen=True)
class JointCandidateFit:
    model: JointTemporalField
    history: list
    best_epoch: int
    dataset_fingerprint: dict
    parent_identity: str
    parameter_update_l2: dict
    normalization_policy: str = NORMALIZATION
    resumed_from_epoch: int = 0
    resumed_from_batch: int = 0


def _budget(epochs, batch_size, lr, seed, device, candidate_id, recovery):
    # Reject unsupported execution before copying a model or constructing Adam.
    if str(torch.device(device)) != "cpu":
        raise ValueError("joint candidates support CPU only, without fallback")
    for key, value, lower, upper in (("epochs", epochs, 1, 256), ("batch_size", batch_size, 1, 1024),
                                     ("seed", seed, 0, 2**32 - 1)):
        if type(value) is not int or not lower <= value <= upper:
            raise ValueError("invalid joint candidate " + key)
    if type(lr) not in (float, int) or not math.isfinite(lr) or not 0 < lr <= 1:
        raise ValueError("invalid joint candidate learning rate")
    if ((candidate_id is not None or recovery) and (not isinstance(candidate_id, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}", candidate_id))):
        raise ValueError("joint candidate recovery requires a stable candidate identity")
    return {"epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed}


def fit_joint_candidate(parent, evidence, data, *, epochs=4, batch_size=8, lr=.001, seed=42,
                        device="cpu", candidate_id=None, resume=None, on_epoch=None,
                        on_resume=None, check=lambda point: None, checkpoint_interval_batches=0, on_batch=None):
    """Inherit both networks, freeze every buffer and start a new shared Adam.

    Physical-field MSE is scaled by the frozen parent's field_scale; validation
    selects the first best epoch. Test windows are not used for selection.
    Recovery binds the direct parent's full numerical identity, actual candidate
    data, budget and stable candidate ID. It restores all Adam parameters and
    RNG, not a parent optimizer. Update norms always reference the parent weights.
    Positive batch intervals require both persistence callbacks; each checkpoint
    follows the complete shared Adam update of both networks, never half a step.
    fork_rng isolates sequential/process callers, not concurrent Torch threads.
    """
    budget = _budget(epochs, batch_size, lr, seed, device, candidate_id,
        resume is not None or on_epoch is not None or on_resume is not None)
    interval = checkpoint_interval_batches
    validate_batch_options(interval, torch.device(device), on_batch, on_epoch)
    fingerprint = validate_joint_candidate_data(parent, evidence, data, batch_size,
        check=lambda: check("joint_candidate_identity"))
    context = {"candidate_id": candidate_id, "parent_identity": parent_identity(parent, evidence),
        "dataset_fingerprint": fingerprint, "device": "cpu", "budget": budget,
        "normalization_policy": NORMALIZATION, "loss": "train_scaled_physical_field_mse"}
    check("joint_candidate_before_copy")
    model = deepcopy(parent.model).cpu()
    initial = {key: value.detach().clone() for key, value in model.named_parameters()}
    fields = torch.from_numpy(np.array(data.flat_fields, copy=True))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        optimizer = torch.optim.Adam(model.parameters(), lr=lr)
        generator = torch.Generator().manual_seed(seed)
        history, best_state, best_epoch, completed = [], None, 0, 0
        progress, resumed_batch = None, 0
        if resume is not None:
            validate_resume(resume, model, optimizer, context, len(data.plans["train"]), torch.device("cpu"),
                check=check, expected_schema=SCHEMA, parameters=model.parameters(), batch_interval=interval)
            model.load_state_dict(resume["model_state_dict"], strict=True)
            optimizer.load_state_dict(cpu_copy(resume["optimizer_state_dict"]))
            generator.set_state(resume["sampler_state"])
            torch.set_rng_state(resume["torch_rng_state"])
            history, best_state = cpu_copy(resume["history"]), cpu_copy(resume["best_state_dict"])
            best_epoch, completed = resume["best_epoch"], resume["completed_epoch"]
            if interval:
                progress, resumed_batch = cpu_copy(resume["batch_progress"]), resume["completed_batches"]
            if on_resume is not None:
                on_resume(cpu_copy(resume))
        def snapshot():
            return capture_resume("candidate", context, model, optimizer, generator, history, best_epoch, best_state,
                                  interval=interval, progress=progress,
                                  schema="joint-candidate-batch-v1" if interval else SCHEMA)
        check("joint_candidate_initialized")
        for epoch in range(completed + 1, epochs + 1):
            totals = {}
            for split in ("train", "validation"):
                training, plan = split == "train", data.plans[split]
                model.train(training)
                if training and interval:
                    if progress is None:
                        progress = start_epoch(generator, len(plan))
                    order = progress["permutation"].tolist()
                else:
                    order = torch.randperm(len(plan), generator=generator).tolist() if training else range(len(plan))
                total = progress["train_total"] if training and interval else 0.
                start = progress["cursor"] if training and interval else 0
                for offset in range(start, len(plan), batch_size):
                    check("joint_candidate_" + split + "_batch")
                    pairs = [plan[index] for index in order[offset:offset + batch_size]]
                    x = torch.stack([fields[window] for window, _ in pairs]).flatten(1)
                    y = torch.stack([fields[target] for _, target in pairs])
                    with torch.set_grad_enabled(training):
                        loss = ((model(x) - y) / model.field_scale).square().mean()
                        if not torch.isfinite(loss):
                            raise ValueError("nonfinite joint candidate field loss")
                        if training:
                            optimizer.zero_grad()
                            loss.backward()
                            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                                raise ValueError("joint candidate gradient path is missing or nonfinite")
                            optimizer.step()
                            if any(not torch.isfinite(p).all() for p in model.parameters()):
                                raise ValueError("nonfinite joint candidate parameters")
                    total += float(loss.detach()) * len(pairs)
                    if training and interval:
                        progress.update(cursor=offset + len(pairs), train_total=total)
                        batches = (progress["cursor"] + batch_size - 1) // batch_size
                        if batches % interval == 0 or progress["cursor"] == len(plan):
                            on_batch(snapshot())
                        check("joint_candidate_train_batch_complete")
                totals[split] = total / len(plan)
            history.append({"epoch": epoch, "train_loss": totals["train"], "val_loss": totals["validation"]})
            if best_state is None or totals["validation"] < history[best_epoch - 1]["val_loss"]:
                best_epoch, best_state = epoch, cpu_copy(model.state_dict())
            progress = None
            if on_epoch is not None:
                on_epoch(snapshot())
            check("joint_candidate_epoch_complete")
        model.load_state_dict(best_state, strict=True)
        model.eval()
    updates = {prefix: sum(float((p.detach() - initial[key]).double().square().sum())
        for key, p in model.named_parameters() if key.startswith(prefix + ".")) ** .5
        for prefix in ("network", "residual_decoder")}
    return JointCandidateFit(model, history, best_epoch, fingerprint, context["parent_identity"], updates,
                             resumed_from_epoch=completed, resumed_from_batch=resumed_batch)
