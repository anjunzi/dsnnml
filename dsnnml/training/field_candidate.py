"""Internal CPU inherited condition-to-field training with complete epoch recovery.

Caller supplies an authenticated, validated ordinary or inherited parent and pinned arrays.
This does not grant public admission or refit POD/RBF/normalization. Candidate
snapshots require a distinct frozen-parent producer, not the ordinary fit writer.
"""

import hashlib
import json
import math
import re
from copy import deepcopy
from dataclasses import dataclass
from types import SimpleNamespace

import numpy as np
import torch

from dsnnml.models.field_surrogate import FieldSurrogate
from dsnnml.training.field_candidate_identity import (
    _plans,
    field_candidate_fingerprint,
    field_coordinate_identity,
)
from dsnnml.training.field_inherited_evidence import validate_field_source_evidence
from dsnnml.training.temporal_candidate_resume import cpu_copy, validate_resume

SCHEMA = "field-candidate-epoch-v1"
MAX_ACTIVATION_ELEMENTS = 64 * 1024 * 1024


@dataclass(frozen=True)
class FieldCandidateFit:
    model: FieldSurrogate
    history: list
    best_epoch: int
    dataset_fingerprint: dict
    parent_identity: str
    resumed_from_epoch: int
    context: dict
    normalization_policy: str = "frozen_parent_pod_rbf_and_normalization"


def field_parent_identity(model, evidence):
    digest = hashlib.sha256(json.dumps({"config": vars(model.config), "evidence": evidence,
        "rbf_c": model.rbf.c}, sort_keys=True, allow_nan=False).encode("utf-8"))
    for name, value in sorted(model.state_dict().items()):
        digest.update(json.dumps([name, list(value.shape)], separators=(",", ":")).encode("ascii"))
        digest.update(value.detach().cpu().numpy().astype("<f4", copy=False).tobytes(order="C"))
    return digest.hexdigest()


def validate_field_candidate_arrays(parent, evidence, arrays, batch_size, *, check=lambda point: None):
    """Shared data eligibility; no optimizer, device transfer or fitting."""
    if type(parent) is not FieldSurrogate or any(p.device.type != "cpu" for p in parent.state_dict().values()):
        raise ValueError("field candidate requires a validated CPU FieldSurrogate parent")
    if type(batch_size) is not int or not 1 <= batch_size <= 1024:
        raise ValueError("field candidate batch_size must be 1..1024")
    config = parent.config
    validate_field_source_evidence(evidence, vars(config))
    kwargs = dict(condition_variables=config.cond_variables, field_variables=config.field_variables,
                  check=lambda: check("field_candidate_identity"))
    spatial = field_coordinate_identity(parent.rbf.source_coords.numpy(), parent.rbf.target_coords.numpy(), **kwargs)
    if spatial != evidence["dataset_fingerprint"]["spatial_sha256"]:
        raise ValueError("field candidate parent coordinates changed")
    identity = field_candidate_fingerprint(arrays, sequence_length=config.seq_len, stride=evidence["stride"], **kwargs)
    if identity["spatial_sha256"] != spatial:
        raise ValueError("field candidate ordered coordinates/axes differ from parent")
    if identity["training_sha256"] == evidence["dataset_fingerprint"]["training_sha256"]:
        raise ValueError("field candidate requires new actual condition/coarse training observations")
    plans = _plans(len(arrays["conditions"]), config.seq_len, evidence["stride"])
    actual_batch = min(batch_size, max(plan[5] for plan in plans))
    width = config.seq_len * (config.cond_dim + config.coarse_dim + config.pod_modes + 4 * sum(config.hidden_dims))
    if width * actual_batch > MAX_ACTIVATION_ELEMENTS:
        raise ValueError("field candidate activation estimate budget exceeded")
    return identity


def fit_field_candidate(parent, evidence, arrays, *, epochs=4, batch_size=8, lr=.001, seed=42,
                        device="cpu", candidate_id, resume=None, on_epoch=None, check=lambda point: None):
    """Train only inherited LSTM using new AdamW; validation chooses best weights.

    Windows use matching conditions/coarse coefficients, not next-step targets.
    Parent/frozen buffers and caller RNG stay unchanged. Recovery is CPU-only in
    this internal first implementation; invalid checkpoints never reset silently.
    """
    if (type(epochs) is not int or not 1 <= epochs <= 256 or type(seed) is not int or not 0 <= seed < 2**32
            or type(lr) not in (float, int) or not math.isfinite(lr) or not 0 < lr <= 1
            or device != "cpu" or not isinstance(candidate_id, str)
            or re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", candidate_id) is None):
        raise ValueError("invalid field candidate CPU budget or identity")
    identity = validate_field_candidate_arrays(parent, evidence, arrays, batch_size, check=check)
    context = {"candidate_id": candidate_id, "parent_identity": field_parent_identity(parent, evidence),
               "dataset_fingerprint": identity, "device": "cpu",
               "budget": {"epochs": epochs, "batch_size": batch_size, "lr": lr, "seed": seed}}
    check("field_candidate_before_copy")
    model = deepcopy(parent).cpu()
    config = model.config
    conditions = torch.from_numpy(np.array(arrays["conditions"], copy=True))
    with torch.no_grad():
        coefficients = model.pod.encode(torch.from_numpy(np.array(arrays["coarse_fields"], copy=True)))
    if not torch.isfinite(coefficients).all():
        raise ValueError("nonfinite frozen POD coefficient targets")
    plans = {p[0]: range(p[1], p[2] - config.seq_len + 1, p[4])
             for p in _plans(len(conditions), config.seq_len, evidence["stride"])}
    for parameter in model.parameters():
        parameter.requires_grad_(False)
    for parameter in model.lstm.parameters():
        parameter.requires_grad_(True)
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(seed)
        generator = torch.Generator().manual_seed(seed)
        optimizer = torch.optim.AdamW(model.lstm.parameters(), lr=lr)
        history, best_state, best_loss, best_epoch, completed = [], None, float("inf"), 0, 0
        if resume is not None:
            adapter = SimpleNamespace(network=model.lstm, state_dict=model.state_dict, named_buffers=model.named_buffers)
            validate_resume(resume, adapter, optimizer, context, len(plans["train"]), torch.device("cpu"),
                            check=check, expected_schema=SCHEMA)
            model.load_state_dict(resume["model_state_dict"], strict=True)
            optimizer.load_state_dict(cpu_copy(resume["optimizer_state_dict"]))
            generator.set_state(resume["sampler_state"])
            torch.set_rng_state(resume["torch_rng_state"])
            history, best_state = cpu_copy(resume["history"]), cpu_copy(resume["best_state_dict"])
            best_epoch, completed = resume["best_epoch"], resume["completed_epoch"]
            best_loss = history[best_epoch - 1]["val_loss"]
        check("field_candidate_initialized")
        for epoch in range(completed + 1, epochs + 1):
            totals = {}
            for split in ("train", "validation"):
                training, starts = split == "train", plans[split]
                model.train(training)
                order = torch.randperm(len(starts), generator=generator).tolist() if training else range(len(starts))
                total = 0.
                for offset in range(0, len(starts), batch_size):
                    check("field_candidate_" + split + "_batch")
                    indices = [starts[i] for i in order[offset:offset + batch_size]]
                    x = torch.stack([conditions[i:i + config.seq_len] for i in indices])
                    y = torch.stack([coefficients[i:i + config.seq_len] for i in indices])
                    with torch.set_grad_enabled(training):
                        loss = torch.nn.functional.mse_loss(model(x), y)
                        if not torch.isfinite(loss):
                            raise ValueError("nonfinite field candidate loss")
                        if training:
                            optimizer.zero_grad()
                            loss.backward()
                            if any(p.grad is not None and not torch.isfinite(p.grad).all() for p in model.lstm.parameters()):
                                raise ValueError("nonfinite field candidate gradient")
                            optimizer.step()
                            if any(not torch.isfinite(p).all() for p in model.lstm.parameters()):
                                raise ValueError("nonfinite field candidate parameter")
                    total += float(loss.detach()) * len(indices)
                totals[split] = total / len(starts)
            history.append({"epoch": epoch, "train_loss": totals["train"], "val_loss": totals["validation"]})
            if totals["validation"] < best_loss:
                best_epoch, best_loss = epoch, totals["validation"]
                best_state = cpu_copy(model.state_dict())
            if on_epoch is not None:
                on_epoch(cpu_copy({"schema": SCHEMA, "context": context, "completed_epoch": epoch,
                    "history": history, "best_epoch": best_epoch, "model_state_dict": model.state_dict(),
                    "best_state_dict": best_state, "optimizer_state_dict": optimizer.state_dict(),
                    "torch_rng_state": torch.get_rng_state(), "sampler_state": generator.get_state(), "cuda_rng_state": None}))
            check("field_candidate_epoch_complete")
        model.load_state_dict(best_state)
        model.eval()
    for name, value in parent.named_buffers():
        if not torch.equal(value, dict(model.named_buffers())[name]):
            raise ValueError("field candidate modified frozen parent state")
    return FieldCandidateFit(model, history, best_epoch, identity, context["parent_identity"], completed, deepcopy(context))
