"""Strict blackbox state checks, with optional exact CPU random-state recovery."""

import math
from dataclasses import asdict

import torch
from torch.utils.data import RandomSampler, SequentialSampler, TensorDataset

EPOCH_COMPLETION_CONTRACT = "exact-cpu-epoch-completion-v1"


def contract(config, loaders):
    if config.device != "cpu":
        raise ValueError("exact blackbox recovery is CPU-only")
    specs = []
    for loader in loaders:
        if (type(loader.dataset) is not TensorDataset or loader.num_workers != 0
                or type(loader.sampler) not in (RandomSampler, SequentialSampler)
                or getattr(loader.sampler, "generator", loader.generator) is not loader.generator):
            raise ValueError("exact blackbox recovery requires synchronous tensor loaders")
        specs.append({"batch_size": loader.batch_size, "drop_last": loader.drop_last,
                      "count": len(loader.dataset), "sampler": type(loader.sampler).__name__,
                      "dedicated_generator": loader.generator is not None})
    settings = asdict(config)
    settings.pop("checkpoint_dir")
    return {"version": "1.0", "settings": settings, "loaders": specs}


def capture(config, loaders):
    return {"contract": contract(config, loaders), "torch_rng": torch.get_rng_state(),
            "loader_rng": [loader.generator.get_state() if loader.generator is not None else None for loader in loaders]}


def _tensor(value, expected):
    return (isinstance(value, torch.Tensor) and value.device.type == "cpu"
            and value.layout == torch.strided and value.dtype == expected.dtype
            and value.shape == expected.shape and torch.isfinite(value).all())


def batch_loader_contract(loader):
    if (type(loader.dataset) is not TensorDataset or loader.num_workers != 0
            or loader.generator is None or type(loader.sampler) is not RandomSampler
            or loader.sampler.generator is not loader.generator or loader.sampler.replacement
            or loader.drop_last or loader.sampler.num_samples != len(loader.dataset)
            or type(loader.batch_size) is not int or loader.batch_size < 1 or not len(loader.dataset)):
        raise ValueError("batch recovery requires a dedicated shuffled tensor loader without dropping samples")


def validate_batch_selection(payload, config):
    """Replay selection only; do not fit/evaluate or touch any random state."""
    patience = config.early_stopping_patience
    delta = config.early_stopping_min_delta
    if (type(patience) is not int or patience < 1 or type(delta) not in (int, float)
            or not math.isfinite(delta) or delta < 0 or config.lr_scheduler not in {"none", "cosine"}):
        raise ValueError("invalid batch selection configuration")
    best, best_epoch = float("inf"), -1
    for index, record in enumerate(payload["history"], 1):
        if patience == 0:
            raise ValueError("history continues after early stopping")
        expected_lr = (config.lr if config.lr_scheduler == "none" else
                       config.lr * (1 + math.cos(math.pi * (index - 1) / config.epochs)) / 2)
        if not math.isclose(record["lr"], expected_lr, rel_tol=1e-12, abs_tol=1e-15):
            raise ValueError("history learning rate differs from scheduler")
        if record["val_loss"] < best - delta:
            best, best_epoch = record["val_loss"], index
            patience = config.early_stopping_patience
        else:
            patience -= 1
    if (payload["best_epoch"] != best_epoch or payload["best_val_loss"] != best
            or payload["patience_left"] != patience
            or payload.get("stopped_early", False) != (patience == 0)):
        raise ValueError("selection state differs from validation history")
    if best_epoch > 0:
        metrics = payload.get("best_metrics")
        chosen = payload["history"][best_epoch - 1]
        if (not isinstance(metrics, dict) or metrics.get("r2") != chosen["val_r2"]
                or metrics.get("rmse") != chosen["val_rmse"]):
            raise ValueError("best metrics differ from selected history")


def validate(payload, model, optimizer, config, loaders, *, batch_interval=0, epoch_completion=False):
    """Validate without installing tensors or changing the global RNG."""
    saved = payload.get("exact_cpu_state")
    if (not isinstance(saved, dict) or set(saved) != {"contract", "torch_rng", "loader_rng"}
            or saved["contract"] != contract(config, loaders)):
        raise ValueError("missing or changed exact CPU recovery contract")
    states = saved["loader_rng"]
    if not isinstance(states, list) or len(states) != len(loaders):
        raise ValueError("invalid loader RNG states")
    for state, generator in [(saved["torch_rng"], True)] + list(zip(states, [loader.generator for loader in loaders])):
        if generator is None:
            if state is not None:
                raise ValueError("unexpected loader RNG state")
        else:
            if not _tensor(state, torch.get_rng_state()):
                raise ValueError("invalid CPU RNG tensor")
            torch.Generator().set_state(state)
    _validate_training_state(payload, model, optimizer, config, loaders,
                             batch_interval=batch_interval, loader_states=states,
                             epoch_completion=epoch_completion)


def validate_epoch_state(payload, model, optimizer, config, loaders):
    """Check explicit epoch sources without requiring or restoring RNG state.

    Stored tensors are CPU tensors even when the target model uses another
    device. This validates recoverable state, not deterministic trajectories.
    Optional new-order recovery does not call this stricter entry point.
    """
    _validate_training_state(payload, model, optimizer, config, loaders)
    validate_batch_selection(payload, config)


def _validate_training_state(payload, model, optimizer, config, loaders, *,
                             batch_interval=0, loader_states=None, epoch_completion=False):
    """Shared read-only checks; no model/optimizer/RNG state is installed."""
    epoch, history = payload.get("completed_epoch"), payload.get("history")
    if type(batch_interval) is not int or batch_interval < 0:
        raise ValueError("invalid exact recovery batch interval")
    if type(epoch_completion) is not bool:
        raise ValueError("invalid epoch completion opt-in")
    terminal_epoch = "epoch_completion_contract" in payload
    if terminal_epoch and (not epoch_completion or batch_interval
                           or payload["epoch_completion_contract"] != EPOCH_COMPLETION_CONTRACT):
        raise ValueError("epoch completion requires its owned exact CPU contract")
    if not batch_interval and not terminal_epoch and "stopped_early" in payload:
        raise ValueError("epoch stopping declaration lacks its completion contract")
    partial = 0
    if batch_interval:
        from dsnnml.training.cnn_batch_progress import validate_progress

        train = loaders[0]
        batch_loader_contract(train)
        if (type(payload.get("checkpoint_interval_batches")) is not int
                or payload["checkpoint_interval_batches"] != batch_interval):
            raise ValueError("changed batch recovery interval")
        partial = validate_progress(payload.get("batch_progress"), count=len(train.dataset),
                                    batch_size=train.batch_size, completed_batches=payload.get("completed_batches", 0),
                                    generator_state=loader_states[0])
        if epoch == config.epochs and partial:
            raise ValueError("partial progress after final epoch")
    elif (payload.get("checkpoint_interval_batches", 0) != 0
          or payload.get("batch_progress") is not None or payload.get("completed_batches", 0) != 0):
        raise ValueError("batch progress requires explicit opt-in")
    if (type(epoch) is not int or not (0 if partial else 1) <= epoch <= config.epochs or payload.get("total_epochs") != config.epochs
            or not isinstance(history, list) or len(history) != epoch):
        raise ValueError("invalid exact recovery epoch history")
    for index, record in enumerate(history, 1):
        if (not isinstance(record, dict) or record.get("epoch") != index
                or any(type(record.get(key)) not in (int, float) or not math.isfinite(record[key])
                       for key in ("train_loss", "val_loss", "lr", "val_r2", "val_rmse"))):
            raise ValueError("invalid exact recovery metrics")
    if epoch == 0:
        if (type(payload.get("best_epoch")) is not int or payload["best_epoch"] != -1
                or payload.get("best_val_loss") != float("inf")
                or type(payload.get("patience_left")) is not int
                or payload["patience_left"] != config.early_stopping_patience
                or payload.get("best_metrics") is not None or payload.get("best_state_dict") is not None):
            raise ValueError("first partial epoch cannot have validation selection")
    elif (type(payload.get("best_epoch")) is not int or not 1 <= payload["best_epoch"] <= epoch
            or type(payload.get("patience_left")) is not int
            or not (0 if batch_interval or terminal_epoch else 1) <= payload["patience_left"] <= config.early_stopping_patience
            or payload.get("best_val_loss") != history[payload["best_epoch"] - 1]["val_loss"]):
        raise ValueError("invalid exact recovery selection state")
    if batch_interval or terminal_epoch or epoch_completion:
        stopped = payload.get("stopped_early", False)
        if (terminal_epoch and "stopped_early" not in payload
                or type(stopped) is not bool or stopped != (payload["patience_left"] == 0) or (stopped and partial)):
            raise ValueError("invalid batch recovery stopping state")
        validate_batch_selection(payload, config)
    metrics = payload.get("best_metrics")
    metric_names = {"r2", "rmse", "mae", "mape", "max_error"}
    if epoch and (not isinstance(metrics, dict) or set(metrics) != metric_names | {"per_variable"}
                  or not isinstance(metrics["per_variable"], dict)):
        raise ValueError("invalid best metrics")
    metric_values = ([{key: metrics[key] for key in metric_names}] + list(metrics["per_variable"].values())) if epoch else []
    for values in metric_values:
        if (not isinstance(values, dict) or set(values) != metric_names
                or any(type(value) not in (int, float) or not math.isfinite(value) for value in values.values())):
            raise ValueError("nonfinite or incomplete best metrics")
    expected = model.state_dict()
    for name in (("model_state_dict", "best_state_dict") if epoch else ("model_state_dict",)):
        state = payload.get(name)
        if not isinstance(state, dict) or set(state) != set(expected):
            raise ValueError("invalid exact recovery model keys")
        for key, value in state.items():
            if not _tensor(value, expected[key]):
                raise ValueError("invalid exact recovery model tensor")
            if key in {"input_mean", "input_std", "output_mean", "output_std"} and not torch.equal(value, expected[key].detach().cpu()):
                raise ValueError("changed frozen normalization")
            if not partial and payload["best_epoch"] == epoch and name == "best_state_dict" and not torch.equal(value, payload["model_state_dict"][key]):
                raise ValueError("final best model mismatch")
    state = payload.get("optimizer_state_dict")
    if not isinstance(state, dict) or set(state) != {"state", "param_groups"}:
        raise ValueError("invalid exact recovery optimizer")
    groups = optimizer.state_dict()["param_groups"]
    lr = config.lr if config.lr_scheduler == "none" else config.lr * (1 + math.cos(math.pi * epoch / config.epochs)) / 2
    if len(groups) != 1 or not isinstance(state["param_groups"], list) or len(state["param_groups"]) != 1:
        raise ValueError("unsupported optimizer groups")
    actual_group = dict(state["param_groups"][0])
    actual_lr = actual_group.pop("lr", None)
    expected_group = dict(groups[0])
    expected_group.pop("lr")
    if actual_group != expected_group or type(actual_lr) not in (float, int) or not math.isclose(actual_lr, lr, abs_tol=1e-15):
        raise ValueError("changed optimizer settings")
    identifiers = groups[0]["params"]
    if not isinstance(state["state"], dict) or set(state["state"]) != set(identifiers):
        raise ValueError("missing optimizer moments")
    for identifier, parameter in zip(identifiers, model.parameters()):
        moments = state["state"][identifier]
        if not isinstance(moments, dict) or set(moments) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("invalid optimizer moments")
        if (not _tensor(moments["step"], torch.tensor(0.))
                or moments["step"].item() != epoch * len(loaders[0]) + partial):
            raise ValueError("invalid optimizer step")
        if (any(not _tensor(moments[key], parameter) for key in ("exp_avg", "exp_avg_sq"))
                or (moments["exp_avg_sq"] < 0).any()):
            raise ValueError("invalid optimizer moment tensor")
    scheduler = payload.get("scheduler_state_dict")
    if config.lr_scheduler == "none":
        if scheduler is not None:
            raise ValueError("unexpected scheduler")
    elif (not isinstance(scheduler, dict) or scheduler.get("last_epoch") != epoch
          or scheduler.get("T_max") != config.epochs or scheduler.get("base_lrs") != [config.lr]
          or scheduler.get("_step_count") != epoch + 1 or scheduler.get("_get_lr_called_within_step") is not False
          or scheduler.get("eta_min") != 0 or scheduler.get("_last_lr") != [actual_lr]):
        raise ValueError("invalid scheduler state")


def restore_random_state(payload, loaders):
    saved = payload["exact_cpu_state"]
    torch.set_rng_state(saved["torch_rng"])
    for loader, state in zip(loaders, saved["loader_rng"]):
        if loader.generator is not None:
            loader.generator.set_state(state)
