"""A common physical-field objective with uninterrupted gradients into both heads."""

import re
from copy import deepcopy

import numpy as np
import torch

from dsnnml.domain.joint_temporal import validate_joint_allocation, validate_joint_parameters
from dsnnml.domain.temporal_graph import DATA_PARAMETERS
from dsnnml.models.joint_temporal import JointTemporalField
from dsnnml.training.cnn_batch_progress import start_epoch
from dsnnml.training.temporal_field_training import TemporalFieldFit, prepare_temporal_projection


def fit_joint_temporal(data, parameters, *, device="cpu", check=lambda point: None,
                       training_id=None, resume=None, on_epoch=None, on_resume=None,
                       checkpoint_interval_batches=0, on_batch=None):
    validate_joint_parameters(parameters)
    if type(checkpoint_interval_batches) is not int or checkpoint_interval_batches < 0:
        raise ValueError("invalid joint checkpoint interval")
    parameters = dict(parameters)
    configured_interval = parameters.pop("checkpoint_interval_batches", 0)
    if checkpoint_interval_batches and configured_interval and checkpoint_interval_batches != configured_interval:
        raise ValueError("conflicting joint checkpoint intervals")
    checkpoint_interval_batches = checkpoint_interval_batches or configured_interval
    from dsnnml.training.joint_resume import (
        projection_payload,
        recovery_context,
        restore_projection,
        validate_initial,
    )
    from dsnnml.training.temporal_candidate_resume import (
        capture_resume,
        cpu_copy,
        validate_batch_options,
        validate_resume,
    )

    interval = checkpoint_interval_batches
    validate_batch_options(interval, torch.device(device), on_batch, on_epoch)
    recovery = resume is not None or on_epoch is not None or on_resume is not None
    if recovery and (str(torch.device(device)) != "cpu" or not isinstance(training_id, str)
            or not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._:-]{0,255}", training_id)):
        raise ValueError("joint epoch recovery requires CPU and a stable training identity")
    context = recovery_context(data, parameters, training_id)
    check("joint_before_projection")
    projection = restore_projection(resume, context, data, batch_interval=interval) if resume is not None else prepare_temporal_projection(
        data, n_modes=parameters.get("n_modes"), energy_threshold=parameters.get("energy_threshold", .99), check=check)
    projected = projection_payload(projection, context)
    fields = torch.from_numpy(np.array(data.flat_fields, copy=True))
    plan = data.plans["train"]
    fitted = fields[plan.start:plan.stop]
    coefficients = projection.pod.encode(fitted).double()
    mean, scale = coefficients.mean(0).float(), coefficients.std(0, unbiased=False).float().clamp_min(1e-6)
    field_scale = fitted.double().std(0, unbiased=False).float().clamp_min(1e-6)
    dimension, rank = fields.shape[1], projection.pod.config.n_modes
    hidden = parameters.get("decoder_hidden", 16)
    validate_joint_allocation(dimension, rank, hidden)
    selected = torch.device(device)
    if selected.type not in {"cpu", "cuda"} or (selected.type == "cuda" and not torch.cuda.is_available()):
        raise ValueError("joint training requires available CPU/CUDA, without fallback")
    devices = [] if selected.type == "cpu" else [selected.index or 0]
    seed = parameters.get("seed", 42)
    with torch.random.fork_rng(devices=devices):
        torch.random.default_generator.manual_seed(seed)
        if devices:
            with torch.cuda.device(devices[0]):
                torch.cuda.manual_seed(seed)
        model = JointTemporalField(deepcopy(projection.pod), sequence_length=plan.sequence_length,
            hidden_dims=parameters.get("hidden_dims", [16]), coefficient_mean=mean.tolist(),
            coefficient_scale=scale.tolist(), dropout=parameters.get("dropout", 0.),
            decoder_hidden=hidden, field_scale=field_scale.tolist()).to(selected)
        initial = {k: v.detach().cpu().clone() for k, v in model.named_parameters()}
        optimizer = torch.optim.Adam(model.parameters(), lr=parameters.get("lr", .001))
        generator = torch.Generator().manual_seed(seed)
        history, best = [], None
        best_epoch, completed = 0, 0
        batch_progress, resumed_batch = None, 0
        batch = parameters.get("batch_size", 8)
        if resume is not None:
            validate_initial(resume["initial_state"], initial)
            progress = resume["progress"]
            validate_resume(progress, model, optimizer, context, len(plan), selected, check=check,
                expected_schema="joint-temporal-progress-v1", parameters=model.parameters(), batch_interval=interval)
            model.load_state_dict(progress["model_state_dict"], strict=True)
            optimizer.load_state_dict(cpu_copy(progress["optimizer_state_dict"]))
            generator.set_state(progress["sampler_state"])
            torch.set_rng_state(progress["torch_rng_state"])
            history, best = cpu_copy(progress["history"]), cpu_copy(progress["best_state_dict"])
            best_epoch, completed = progress["best_epoch"], progress["completed_epoch"]
            if interval:
                batch_progress, resumed_batch = cpu_copy(progress["batch_progress"]), progress["completed_batches"]
            if on_resume is not None:
                on_resume(cpu_copy(resume))
        def snapshot():
            progress = capture_resume("ordinary", context, model, optimizer, generator, history, best_epoch, best,
                interval=interval, progress=batch_progress,
                schema="joint-temporal-batch-progress-v1" if interval else "joint-temporal-progress-v1")
            return cpu_copy({"schema": "joint-temporal-batch-v1" if interval else "joint-temporal-epoch-v1",
                             "context": context, "projection": projected, "initial_state": initial, "progress": progress})
        for epoch in range(completed + 1, parameters.get("epochs", 4) + 1):
            totals = {}
            for split in ("train", "validation"):
                model.train(split == "train")
                windows = data.plans[split]
                training = split == "train"
                if training and interval:
                    if batch_progress is None:
                        batch_progress = start_epoch(generator, len(windows))
                    order = batch_progress["permutation"].tolist()
                else:
                    order = torch.randperm(len(windows), generator=generator).tolist() if training else list(range(len(windows)))
                total = batch_progress["train_total"] if training and interval else 0.
                offset = batch_progress["cursor"] if training and interval else 0
                for start in range(offset, len(windows), batch):
                    check("joint_" + split + "_batch")
                    pairs = [windows[i] for i in order[start:start + batch]]
                    x = torch.stack([fields[w] for w, _ in pairs]).flatten(1).to(selected)
                    y = torch.stack([fields[t] for _, t in pairs]).to(selected)
                    with torch.set_grad_enabled(split == "train"):
                        loss = ((model(x) - y) / model.field_scale).square().mean()
                        if not torch.isfinite(loss):
                            raise ValueError("nonfinite joint field loss")
                        if split == "train":
                            optimizer.zero_grad()
                            loss.backward()
                            if any(p.grad is None or not torch.isfinite(p.grad).all() for p in model.parameters()):
                                raise ValueError("joint gradient path is missing or nonfinite")
                            optimizer.step()
                    total += float(loss.detach()) * len(pairs)
                    if training and interval:
                        batch_progress.update(cursor=start + len(pairs), train_total=total)
                        batches = (batch_progress["cursor"] + batch - 1) // batch
                        if batches % interval == 0 or batch_progress["cursor"] == len(windows):
                            on_batch(snapshot())
                        check("joint_train_batch_complete")
                totals[split] = total / len(windows)
            history.append({"epoch": epoch, "train_loss": totals["train"], "val_loss": totals["validation"]})
            if best is None or totals["validation"] < history[best_epoch - 1]["val_loss"]:
                best_epoch = epoch
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            batch_progress = None
            if on_epoch is not None:
                on_epoch(snapshot())
            check("joint_epoch_complete")
        model.load_state_dict(best)
        model.cpu().eval()
    report = deepcopy(projection.report)
    report["joint"] = {"loss": "train_scaled_physical_field_mse", "frozen": ["PODReducer"],
        "trainable": ["LSTMBlackbox", "residual_decoder"], "optimizer": "Adam_shared",
        "parameter_update_l2": {prefix: sum(float((p.detach() - initial[k]).square().sum()) for k, p in model.named_parameters()
            if k.startswith(prefix + ".")) ** .5 for prefix in ("network", "residual_decoder")}}
    return TemporalFieldFit(model, history, best_epoch, projection.basis_identity, report,
        data.field_variables, data.point_ids, float(data.times[1] - data.times[0]), projection.source_identity,
        completed, resumed_batch)


def data_parameters(parameters):
    return {k: v for k, v in parameters.items() if k in DATA_PARAMETERS}
