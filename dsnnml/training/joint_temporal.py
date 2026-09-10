"""A common physical-field objective with uninterrupted gradients into both heads."""

from copy import deepcopy

import numpy as np
import torch

from dsnnml.domain.joint_temporal import validate_joint_parameters
from dsnnml.domain.temporal_graph import DATA_PARAMETERS
from dsnnml.models.joint_temporal import JointTemporalField
from dsnnml.training.temporal_field_training import TemporalFieldFit, prepare_temporal_projection


def fit_joint_temporal(data, parameters, *, device="cpu", check=lambda point: None):
    validate_joint_parameters(parameters)
    projection = prepare_temporal_projection(data, n_modes=parameters.get("n_modes"),
        energy_threshold=parameters.get("energy_threshold", .99), check=check)
    fields = torch.from_numpy(np.array(data.flat_fields, copy=True))
    plan = data.plans["train"]
    fitted = fields[plan.start:plan.stop]
    coefficients = projection.pod.encode(fitted).double()
    mean, scale = coefficients.mean(0).float(), coefficients.std(0, unbiased=False).float().clamp_min(1e-6)
    field_scale = fitted.double().std(0, unbiased=False).float().clamp_min(1e-6)
    dimension, rank = fields.shape[1], projection.pod.config.n_modes
    hidden = parameters.get("decoder_hidden", 16)
    if dimension * (rank + hidden + 3) > 4_000_000:
        raise ValueError("joint field decoder exceeds allocation budget")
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
        best_epoch = 0
        batch = parameters.get("batch_size", 8)
        for epoch in range(1, parameters.get("epochs", 4) + 1):
            totals = {}
            for split in ("train", "validation"):
                model.train(split == "train")
                windows = data.plans[split]
                order = torch.randperm(len(windows), generator=generator).tolist() if split == "train" else list(range(len(windows)))
                total = 0.
                for start in range(0, len(windows), batch):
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
                totals[split] = total / len(windows)
            history.append({"epoch": epoch, "train_loss": totals["train"], "val_loss": totals["validation"]})
            if best is None or totals["validation"] < history[best_epoch - 1]["val_loss"]:
                best_epoch = epoch
                best = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
            check("joint_epoch_complete")
        model.load_state_dict(best)
        model.cpu().eval()
    report = deepcopy(projection.report)
    report["joint"] = {"loss": "train_scaled_physical_field_mse", "frozen": ["PODReducer"],
        "trainable": ["LSTMBlackbox", "residual_decoder"], "optimizer": "Adam_shared",
        "parameter_update_l2": {prefix: sum(float((p.detach() - initial[k]).square().sum()) for k, p in model.named_parameters()
            if k.startswith(prefix + ".")) ** .5 for prefix in ("network", "residual_decoder")}}
    return TemporalFieldFit(model, history, best_epoch, projection.basis_identity, report,
        data.field_variables, data.point_ids, float(data.times[1] - data.times[0]), projection.source_identity)


def data_parameters(parameters):
    return {k: v for k, v in parameters.items() if k in DATA_PARAMETERS}
