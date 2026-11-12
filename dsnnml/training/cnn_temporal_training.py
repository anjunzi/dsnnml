"""Controlled CPU LSTM fitting over a verified frozen CNN feature stage."""

import copy
import hashlib
from dataclasses import dataclass
from pathlib import Path

import numpy as np
import torch

from dsnnml.domain.cnn_temporal_initialization import bind_fresh_order
from dsnnml.domain.cnn_temporal_training import resolved_training_parameters, training_structure
from dsnnml.domain.cnn_temporal_training import training_parameters as training_parameters
from dsnnml.models.cnn_temporal import FrozenCNNLSTM
from dsnnml.service.cnn_temporal_stage import TemporalFeatureStage, _implementation
from dsnnml.training.cnn_batch_progress import start_epoch
from dsnnml.training.temporal_candidate_resume import (
    capture_resume,
    cpu_copy,
    validate_batch_options,
    validate_resume,
)

SCHEMA = "cnn-temporal-epoch-v1"


def training_context(stage, parameters, *, fresh_order_id=None, checkpoint_interval_batches=0):
    budget = resolved_training_parameters(parameters, checkpoint_interval_batches)
    checkpoint_interval_batches = budget["checkpoint_interval_batches"]
    if type(stage) is not TemporalFeatureStage or stage.descriptor["implementation"] != _implementation():
        raise ValueError("CNN temporal stage implementation changed")
    root = Path(__file__).resolve().parents[1]
    names = ("domain/cnn_temporal_initialization.py", "domain/cnn_temporal_training.py", "domain/lstm_architecture.py", "training/cnn_temporal_training.py", "training/temporal_candidate_resume.py",
             "service/cnn_temporal_training.py", "training/resume_checkpoint.py", "service/checkpoint_integrity.py",
             "models/cnn_temporal.py", "models/lstm_blackbox.py", "training/cnn_batch_progress.py")
    context = bind_fresh_order({"contract": SCHEMA, "stage_identity": stage.descriptor["stage_identity"],
            "feature_artifact_sha256": stage.artifact_sha256, "budget": budget,
            "implementation": {name: hashlib.sha256((root / name).read_bytes()).hexdigest() for name in names}}, fresh_order_id)
    if type(checkpoint_interval_batches) is not int or checkpoint_interval_batches < 0:
        raise ValueError("invalid CNN temporal checkpoint interval")
    if checkpoint_interval_batches:
        context.update(contract="cnn-temporal-batch-v1", checkpoint_interval_batches=checkpoint_interval_batches)
    return context


@dataclass(frozen=True)
class CnnTemporalFit:
    model: object
    history: list
    best_epoch: int
    resumed_from_epoch: int
    context: dict
    resumed_from_batch: int = 0


def _validate_resume(payload, model, optimizer, context, count, check, *, batch_interval=0):
    validate_resume(payload, model, optimizer, context, count, torch.device("cpu"),
                    check=check, expected_schema=SCHEMA, batch_interval=batch_interval)
    # The shared validator checks all fixed buffers. Frozen CNN parameters are
    # parameters, not buffers, and must additionally match the verified source.
    fixed = {name: value for name, value in model.named_parameters() if not value.requires_grad}
    for key in ("model_state_dict", "best_state_dict"):
        if payload[key] is None:
            continue  # Shared validation permits this only before the first full epoch.
        if any(not torch.equal(payload[key][name], value) for name, value in fixed.items()):
            raise ValueError("CNN temporal recovery changed frozen encoder weights")


def fit_cnn_temporal(stage, parameters, *, resume=None, on_epoch=None, on_start=None, check=lambda point: None,
                     fresh_order_id=None, checkpoint_interval_batches=0, on_batch=None):
    """Internal supervised-worker kernel; validation-only selection, no test fit.

    Complete updates/epochs include current/best weights, Adam, shuffle and
    CPU Dropout RNG. Persistence callbacks must commit before returning.
    This kernel is reached through the controlled graph, not a direct HTTP API.
    """
    parameters = resolved_training_parameters(parameters, checkpoint_interval_batches)
    interval = parameters["checkpoint_interval_batches"]
    validate_batch_options(interval, torch.device("cpu"), on_batch, on_epoch)
    context = training_context(stage, parameters, fresh_order_id=fresh_order_id, checkpoint_interval_batches=interval)
    budget = context["budget"]
    structure = training_structure(budget)
    count = len(stage.data.target_indices["train"])
    length, width = stage.data.parameters["sequence_length"], stage.encoder.feature_dim
    batch = min(budget["batch_size"], max(len(stage.data.target_indices[s]) for s in ("train", "validation")))
    if batch * length * (width + 4 * sum(structure["hidden_dims"])) * 4 > 32 * 1024 * 1024:
        raise ValueError("CNN temporal training batch activation estimate exceeds 32 MiB")
    check("cnn_temporal_train_start")
    mean, scale = (torch.tensor(stage.descriptor[name], dtype=torch.float32) for name in ("target_mean", "target_scale"))
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(budget["seed"])
        model = FrozenCNNLSTM(stage.encoder, length, mean, scale, **structure)
        state_bytes = sum(v.numel() * v.element_size() for v in model.state_dict().values())
        train_bytes = sum(v.numel() * v.element_size() for v in model.network.parameters())
        if 2 * (state_bytes + train_bytes) > 120 * 1024 * 1024:
            raise ValueError("CNN temporal checkpoint tensor estimate exceeds 120 MiB")
        optimizer = torch.optim.Adam(model.network.parameters(), lr=budget["lr"])
        generator = torch.Generator().manual_seed(budget["seed"])
        history, completed, best_epoch, best_loss, best_state = [], 0, 0, float("inf"), None
        progress, resumed_batch = None, 0
        if resume is not None:
            _validate_resume(resume, model, optimizer, context, count, check, batch_interval=interval)
            model.load_state_dict(resume["model_state_dict"], strict=True)
            optimizer.load_state_dict(resume["optimizer_state_dict"])
            torch.set_rng_state(resume["torch_rng_state"])
            generator.set_state(resume["sampler_state"])
            history, completed = copy.deepcopy(resume["history"]), resume["completed_epoch"]
            best_epoch, best_state = resume["best_epoch"], cpu_copy(resume["best_state_dict"])
            best_loss = history[best_epoch - 1]["val_loss"] if best_epoch else float("inf")
            if interval:
                progress, resumed_batch = cpu_copy(resume["batch_progress"]), resume["completed_batches"]
        def snapshot():
            return capture_resume("ordinary", context, model, optimizer, generator, history, best_epoch, best_state,
                                  interval=interval, progress=progress,
                                  schema="cnn-temporal-batch-v1" if interval else SCHEMA)
        if on_start is not None:
            on_start(model, completed)
        for epoch in range(completed + 1, budget["epochs"] + 1):
            totals = {}
            for split in ("train", "validation"):
                training = split == "train"
                size = len(stage.data.target_indices[split])
                if training and interval:
                    if progress is None:
                        progress = start_epoch(generator, size)
                    order = progress["permutation"].tolist()
                else:
                    order = torch.randperm(size, generator=generator).tolist() if training else list(range(size))
                model.train(training)
                total = progress["train_total"] if training and interval else 0.
                offset = progress["cursor"] if training and interval else 0
                for start in range(offset, size, budget["batch_size"]):
                    check("cnn_temporal_" + split + "_batch")
                    windows = [stage.window(split, i) for i in order[start:start + budget["batch_size"]]]
                    x, y = (torch.from_numpy(np.stack([pair[i] for pair in windows])) for i in (0, 1))
                    with torch.set_grad_enabled(training):
                        loss = (((model.forward_features(x) - y) / scale) ** 2).mean()
                        if not torch.isfinite(loss):
                            raise ValueError("nonfinite CNN temporal loss")
                        if training:
                            optimizer.zero_grad()
                            loss.backward()
                            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.network.parameters()):
                                raise ValueError("missing or nonfinite CNN temporal gradients")
                            optimizer.step()
                            if any(not torch.isfinite(p).all() for p in model.network.parameters()):
                                raise ValueError("nonfinite CNN temporal weights")
                            if any(not torch.isfinite(v).all() for state in optimizer.state.values() for v in state.values()
                                   if isinstance(v, torch.Tensor)):
                                raise ValueError("nonfinite CNN temporal Adam state")
                    total += float(loss.detach()) * len(windows)
                    if training and interval:
                        progress.update(cursor=start + len(windows), train_total=total)
                        batches = (progress["cursor"] + budget["batch_size"] - 1) // budget["batch_size"]
                        if batches % interval == 0 or progress["cursor"] == size:
                            on_batch(snapshot())
                        check("cnn_temporal_train_batch_complete")
                totals[split] = total / size
            history.append({"epoch": epoch, "train_loss": totals["train"], "val_loss": totals["validation"]})
            if totals["validation"] < best_loss:
                best_epoch, best_loss, best_state = epoch, totals["validation"], cpu_copy(model.state_dict())
            progress = None
            if on_epoch is not None:
                on_epoch(snapshot())
            check("cnn_temporal_epoch_complete")
        check("cnn_temporal_training_complete")
        model.load_state_dict(best_state, strict=True)
        model.eval()
    return CnnTemporalFit(model, history, best_epoch, completed, context, resumed_batch)
