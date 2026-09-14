"""Independent supervised grid regression with a physical-value ONNX contract."""

from __future__ import annotations

import hashlib
import json
import logging
import math
import os
import pickle
import shutil
import tempfile
from contextlib import contextmanager
from datetime import datetime, timezone
from pathlib import Path
from typing import Any

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_runner import NodeExecutionContext, NodeExecutionResult

_LOGGER = logging.getLogger(__name__)
_TRAINING_CONTRACT = "cnn-grid-epoch-v2"


def _training_contract(parameters):
    return "cnn-grid-batch-v1" if parameters.get("checkpoint_interval_batches", 0) else _TRAINING_CONTRACT


class _PublicationRollbackError(RuntimeError):
    """A prior delivery remains in the recovery directory for operator repair."""


@contextmanager
def _staging_directory(workspace: Path):
    directory = Path(tempfile.mkdtemp(prefix=".cnn-delivery-", dir=workspace))
    preserve = False
    try:
        yield directory
    except _PublicationRollbackError:
        preserve = True
        raise
    finally:
        if not preserve:
            try:
                shutil.rmtree(directory)
            except OSError as error:
                # Cleanup cannot invalidate an already published delivery or
                # hide the original training/export failure.
                _LOGGER.warning("CNN staging cleanup failed for %s: %s", directory, error)


def _cancel(context: NodeExecutionContext, point: str) -> None:
    if context.cancellation_token is not None:
        context.cancellation_token.raise_if_requested(point)


def _parameters(context: NodeExecutionContext) -> dict[str, Any]:
    defaults = {
        "channels": [16, 32], "kernel_size": 3, "epochs": 20,
        "batch_size": 16, "lr": 0.001, "seed": 42,
    }
    required = {"input_variables", "output_variables", "grid_height", "grid_width"}
    raw = context.parameters
    unknown = set(raw) - set(defaults) - required - {"checkpoint_interval_batches", "incremental"}
    if unknown:
        raise ValueError(f"unknown CNN parameters: {sorted(unknown)}")
    if required - set(raw):
        raise ValueError(f"CNN requires parameters: {sorted(required - set(raw))}")
    parameters = {**defaults, **raw}
    if "incremental" in parameters:
        from dsnnml.domain.incremental import validate_incremental

        validate_incremental(parameters["incremental"], parameters)
    interval = parameters.get("checkpoint_interval_batches", 0)
    if type(interval) is not int or interval < 0:
        raise ValueError("checkpoint_interval_batches must be a nonnegative integer")
    if interval == 0:
        parameters.pop("checkpoint_interval_batches", None)
    for name in ("input_variables", "output_variables"):
        value = parameters[name]
        if not isinstance(value, list) or not value or not all(
            isinstance(item, str) and item.strip() for item in value
        ):
            raise ValueError(f"{name} must be a non-empty list of variable names")
        names = [item.strip() for item in value]
        if len(set(names)) != len(names):
            raise ValueError(f"{name} must contain unique variable names")
        parameters[name] = names
    for name in ("grid_height", "grid_width", "kernel_size", "epochs", "batch_size", "seed"):
        value = parameters[name]
        minimum = 0 if name == "seed" else (2 if name.startswith("grid_") else 1)
        if isinstance(value, bool) or not isinstance(value, int) or value < minimum:
            raise ValueError(f"{name} must be an integer >= {minimum}")
    if parameters["seed"] >= 2**32:
        raise ValueError("seed must be smaller than 2**32")
    if parameters["kernel_size"] % 2 != 1:
        raise ValueError("kernel_size must be odd to preserve grid dimensions")
    channels = parameters["channels"]
    if not isinstance(channels, list) or not channels or any(
        isinstance(item, bool) or not isinstance(item, int) or item < 1 for item in channels
    ):
        raise ValueError("channels must be a non-empty list of positive integers")
    parameters["channels"] = list(channels)
    lr = parameters["lr"]
    if isinstance(lr, bool) or not isinstance(lr, (int, float)) or not math.isfinite(lr) or lr <= 0:
        raise ValueError("lr must be a finite positive number")
    parameters["lr"] = float(lr)
    return parameters


def _sha256(path: Path, context: NodeExecutionContext) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            _cancel(context, "cnn_artifact_hash")
            digest.update(chunk)
    return digest.hexdigest()


def _training_fingerprint(context, parameters, dataset_sha256):
    encoded = json.dumps({
        "training_contract": _training_contract(parameters),
        "execution_fingerprint": context.execution_fingerprint,
        "parameters": parameters,
        "dataset_sha256": dataset_sha256,
    }, sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def _cpu_state(value):
    """Own a complete immutable epoch snapshot, including optimizer tensors."""
    import torch

    if torch.is_tensor(value):
        return value.detach().cpu().clone()
    if isinstance(value, dict):
        return {name: _cpu_state(item) for name, item in value.items()}
    if isinstance(value, list):
        return [_cpu_state(item) for item in value]
    if isinstance(value, tuple):
        return tuple(_cpu_state(item) for item in value)
    return value


def _validate_epoch_state(payload, model, optimizer, normalization, parameters, train_count, device):
    """Validate every persisted training state before mutating live resources."""
    import torch

    required = {
        "schema_version", "kind", "component", "node_id", "execution_fingerprint",
        "completed_epoch", "total_epochs", "training_contract", "training_fingerprint",
        "dataset_sha256", "training_device_type", "training_device_index", "parameters",
        "model_state_dict", "optimizer_state_dict", "best_state_dict", "best_epoch",
        "best_val_loss", "history", "torch_rng_state", "cuda_rng_state",
        "data_loader_generator_state", *normalization,
    }
    batch_mode = bool(parameters.get("checkpoint_interval_batches", 0))
    if batch_mode:
        required.update({"batch_progress", "completed_batches"})
    if set(payload) != required or payload["training_contract"] != _training_contract(parameters):
        raise ValueError("invalid CNN checkpoint fields or training contract")
    epoch = payload["completed_epoch"]
    total_epochs = payload["total_epochs"]
    if (
        type(epoch) is not int or not (0 if batch_mode else 1) <= epoch <= parameters["epochs"]
        or type(total_epochs) is not int or total_epochs != parameters["epochs"]
        or payload["parameters"] != parameters
    ):
        raise ValueError("invalid completed epoch or parameters")
    partial_batches = 0
    if batch_mode:
        from dsnnml.training.cnn_batch_progress import validate_progress

        partial_batches = validate_progress(payload["batch_progress"], count=train_count,
            batch_size=parameters["batch_size"], completed_batches=payload["completed_batches"],
            generator_state=payload["data_loader_generator_state"])
        if (epoch == 0 and not partial_batches) or (epoch == parameters["epochs"] and partial_batches):
            raise ValueError("invalid CNN partial epoch position")

    def nonnegative_number(value):
        return type(value) in (int, float) and math.isfinite(value) and value >= 0

    history = payload["history"]
    if not isinstance(history, list) or len(history) != epoch:
        raise ValueError("incomplete CNN epoch history")
    for number, record in enumerate(history, start=1):
        if (
            not isinstance(record, dict)
            or set(record) != {"epoch", "train_loss", "val_loss", "lr"}
            or type(record["epoch"]) is not int or record["epoch"] != number
            or not nonnegative_number(record["train_loss"])
            or not nonnegative_number(record["val_loss"])
            or type(record["lr"]) not in (int, float) or record["lr"] != parameters["lr"]
        ):
            raise ValueError("invalid CNN epoch history")
    best = min(history, key=lambda record: record["val_loss"]) if history else {"epoch": 0, "val_loss": float("inf")}
    if (
        type(payload["best_epoch"]) is not int or payload["best_epoch"] != best["epoch"]
        or (epoch > 0 and not nonnegative_number(payload["best_val_loss"]))
        or payload["best_val_loss"] != best["val_loss"]
    ):
        raise ValueError("best CNN model does not match validation history")

    def tensor_matches(actual, expected):
        return (
            torch.is_tensor(actual) and actual.device.type == "cpu"
            and actual.layout == torch.strided and actual.dtype == expected.dtype
            and actual.shape == expected.shape and torch.isfinite(actual).all()
        )

    for name, expected in normalization.items():
        actual = payload[name]
        if not tensor_matches(actual, expected) or not torch.equal(actual, expected):
            raise ValueError("CNN normalization does not match training data")
    expected_state = model.state_dict()
    batches = math.ceil(train_count / parameters["batch_size"])
    for key, state_epoch in (("model_state_dict", epoch), ("best_state_dict", best["epoch"])):
        state = payload[key]
        if key == "best_state_dict" and epoch == 0:
            if state is not None:
                raise ValueError("CNN best model cannot precede validation")
            continue
        expected_steps = state_epoch * batches + (partial_batches if key == "model_state_dict" else 0)
        if not isinstance(state, dict) or set(state) != set(expected_state):
            raise ValueError("invalid CNN model state")
        for name, expected in expected_state.items():
            actual = state[name]
            if not tensor_matches(actual, expected):
                raise ValueError("invalid CNN model tensor")
            if name.endswith("running_var") and (actual < 0).any():
                raise ValueError("invalid CNN batch normalization variance")
            if name.endswith("num_batches_tracked") and actual.item() != expected_steps:
                raise ValueError("invalid CNN batch normalization step")
            if state_epoch == epoch and not partial_batches and not torch.equal(actual, payload["model_state_dict"][name]):
                raise ValueError("best CNN state differs from its final epoch")

    saved_optimizer = payload["optimizer_state_dict"]
    if not isinstance(saved_optimizer, dict) or set(saved_optimizer) != {"state", "param_groups"}:
        raise ValueError("invalid CNN Adam state")
    groups = saved_optimizer["param_groups"]
    if not isinstance(groups, list) or groups != optimizer.state_dict()["param_groups"]:
        raise ValueError("CNN Adam settings do not match parameters")
    states = saved_optimizer["state"]
    identifiers = groups[0]["params"]
    if (
        not isinstance(states, dict) or set(states) != set(identifiers)
        or any(type(identifier) is not int for identifier in states)
    ):
        raise ValueError("incomplete CNN Adam state")
    for identifier, parameter in zip(identifiers, model.parameters()):
        state = states[identifier]
        if not isinstance(state, dict) or set(state) != {"step", "exp_avg", "exp_avg_sq"}:
            raise ValueError("invalid CNN Adam moments")
        for name in ("exp_avg", "exp_avg_sq"):
            actual = state[name]
            if not tensor_matches(actual, parameter) or (name == "exp_avg_sq" and (actual < 0).any()):
                raise ValueError("invalid CNN Adam moment tensor")
        step = state["step"]
        if (
            not tensor_matches(step, torch.tensor(0.0))
            or step.item() != epoch * batches + partial_batches
        ):
            raise ValueError("invalid CNN Adam step")

    for name in ("torch_rng_state", "data_loader_generator_state"):
        state = payload[name]
        if not tensor_matches(state, torch.get_rng_state()):
            raise ValueError("invalid CNN CPU random state")
        torch.Generator().set_state(state)
    cuda_state = payload["cuda_rng_state"]
    if device.type == "cuda":
        if not tensor_matches(cuda_state, torch.cuda.get_rng_state(device)):
            raise ValueError("invalid CNN CUDA random state")
        torch.Generator(device=device).set_state(cuda_state)
    elif cuda_state is not None:
        raise ValueError("CPU CNN checkpoint contains CUDA state")
    return epoch, [dict(record) for record in history], best["epoch"], best["val_loss"]


def _resume_payload(store, runtime, *, local_only=False):
    """Prefer this Run, then its explicit source, then verified indexed epochs."""
    source_run_id = runtime.metadata.get("resume_source_run_id") or ""
    source_workspace = runtime.sibling_workspace(source_run_id) if source_run_id else None
    # RunCheckpointStore validates path, size, digest and uses weights_only;
    # malformed serializer content is a rejected resume, not a training failure.
    try:
        payload, local_status = store.load(store.root)
        if payload is not None:
            return payload, local_status, runtime.run_id
        if local_only:
            return None, local_status, ""
        restored = store.restore(
            source_workspace / "checkpoints" / "in_progress" if source_workspace else None,
            source_job_id=source_run_id,
        )
        status = restored.status
        if restored.payload is None and local_status != "manifest_not_found":
            status = local_status
        return restored.payload, status, restored.source_job_id
    except (OSError, ValueError, TypeError, RuntimeError, EOFError, pickle.UnpicklingError):
        return None, "checkpoint_load_failed", ""


def _publish(staged: list[tuple[Path, Path]], context: NodeExecutionContext) -> None:
    """Commit one delivery, restoring pre-existing files on a failed commit."""
    touched = []
    _cancel(context, "cnn_before_publish")
    for _source, destination in staged:
        if destination.exists() and not destination.is_file():
            raise ValueError(f"CNN output target must be a regular file: {destination.name}")
    try:
        for number, (source, destination) in enumerate(staged):
            _cancel(context, "cnn_publish")
            destination.parent.mkdir(parents=True, exist_ok=True)
            backup = source.parent / f"backup-{number}" if destination.exists() else None
            if backup is not None:
                os.replace(destination, backup)
            touched.append((destination, backup))
            os.replace(source, destination)
        _cancel(context, "cnn_after_publish")
    except BaseException as error:
        # Do not check cancellation during rollback: restoration must finish.
        unrestored = []
        for destination, backup in reversed(touched):
            try:
                if backup is not None:
                    os.replace(backup, destination)
                else:
                    destination.unlink(missing_ok=True)
            except OSError as restore_error:
                unrestored.append({
                    "destination": str(destination), "backup": str(backup) if backup else None,
                    "error": str(restore_error),
                })
        if unrestored:
            recovery = staged[0][0].parent / "recovery.json"
            try:
                recovery.write_text(json.dumps({
                    "publication_error": str(error), "unrestored_files": unrestored,
                }, ensure_ascii=False, indent=2), encoding="utf-8")
            except OSError:
                # Preserve the directory even if its recovery index cannot be
                # written; the exception still names every retained backup.
                pass
            raise _PublicationRollbackError(
                f"CNN rollback incomplete; recovery directory {recovery.parent}; "
                f"unrestored files: {unrestored}"
            ) from error
        raise


def execute_cnn_field(context: NodeExecutionContext, *, _selection_only=False, _require_completed=False,
                      _required_progress=None, _checkpoint_observer=None) -> NodeExecutionResult:
    """Train one CNN regression head with durable completed-epoch recovery."""
    import torch

    from dsnnml.training.cnn_data import open_cnn_dataset

    if context.component != "CNNFieldEncoder":
        raise ValueError("CNN execution requires component CNNFieldEncoder")
    if context.runtime is None:
        raise ValueError("CNNFieldEncoder requires node runtime resources")
    if set(context.inputs) != {"training_data"}:
        raise ValueError("CNNFieldEncoder requires exactly one training_data input")
    overrides = context.runtime.metadata.get("overrides")
    if overrides is not None and (not isinstance(overrides, dict) or overrides):
        raise ValueError("CNN runtime overrides are unsupported; use recipe parameters")
    if "hpo" in context.parameters:
        from dsnnml.service.cnn_search_execution import execute_cnn_search

        return execute_cnn_search(context)
    parameters = _parameters(context)
    artifact = context.inputs["training_data"]
    if artifact.format and artifact.format.lower() not in {"npz", "application/x-npz"}:
        raise ValueError("CNN training_data format must be npz")
    if artifact.metadata.get("contract_id", "grid-supervised-v1") != "grid-supervised-v1":
        raise ValueError("CNN training_data contract_id must be grid-supervised-v1")
    path = artifact.local_path()
    if path is None or not path.is_file() or path.suffix.lower() != ".npz":
        raise ValueError("CNN training_data must be one local NPZ file")
    _cancel(context, "cnn_before_read")
    dataset_sha256 = _sha256(path, context)
    if artifact.checksum and artifact.checksum.split(":")[-1].lower() != dataset_sha256:
        raise ValueError("CNN training_data checksum mismatch")
    device = torch.device(context.runtime.device)
    if device.type not in {"cpu", "cuda"}:
        raise ValueError("CNN training supports only cpu or cuda")
    cuda_index = None
    if device.type == "cuda":
        if not torch.cuda.is_available():
            raise ValueError("CNN CUDA training requested but CUDA is unavailable")
        cuda_index = device.index if device.index is not None else torch.cuda.current_device()
        if cuda_index >= torch.cuda.device_count():
            raise ValueError("CNN CUDA device index is unavailable")
        device = torch.device("cuda", cuda_index)
    with open_cnn_dataset(
        path, parameters, workspace=context.runtime.local_workspace(),
        cancellation_check=lambda: _cancel(context, "cnn_read_chunk"),
    ) as data, torch.random.fork_rng(devices=[] if cuda_index is None else [cuda_index]):
        _cancel(context, "cnn_after_read")
        # torch.manual_seed would also reseed unrelated CUDA devices.
        torch.random.default_generator.manual_seed(parameters["seed"])
        if cuda_index is not None:
            with torch.cuda.device(cuda_index):
                torch.cuda.manual_seed(parameters["seed"])
        if cuda_index is not None and parameters.get("checkpoint_interval_batches", 0):
            # Independent workers must not select nondeterministic convolution
            # updates. Scope and restore flags; leave default epoch runs alone.
            with torch.backends.cudnn.flags(enabled=torch.backends.cudnn.enabled,
                    benchmark=False, deterministic=True, allow_tf32=torch.backends.cudnn.allow_tf32):
                return _execute_dataset(context, parameters, data, device, dataset_sha256, selection_only=_selection_only,
                                        require_completed=_require_completed, required_progress=_required_progress,
                                        checkpoint_observer=_checkpoint_observer)
        return _execute_dataset(context, parameters, data, device, dataset_sha256, selection_only=_selection_only,
                                require_completed=_require_completed, required_progress=_required_progress,
                                checkpoint_observer=_checkpoint_observer)


def _execute_dataset(context, parameters, data, device, dataset_sha256, *, selection_only=False, require_completed=False,
                     required_progress=None, checkpoint_observer=None):
    import numpy as np
    import onnxruntime as ort
    import torch
    from torch.utils.data import DataLoader

    from dsnnml.models.cnn_field import CNNFieldConfig, CNNFieldEncoder
    from dsnnml.service.checkpoint_index import CheckpointIndex
    from dsnnml.training.logger import TrainingLogger
    from dsnnml.training.resume_checkpoint import RunCheckpointStore
    from dsnnml.training.streaming_regression import RegressionAccumulator

    runtime = context.runtime
    workspace = runtime.local_workspace()
    artifact = context.inputs["training_data"]
    dataset_version = artifact.metadata.get("dataset_version", artifact.version)
    dataset_version = dataset_version if isinstance(dataset_version, str) else ""
    split_sizes = {
        "train": len(data.train_grids), "validation": len(data.validation_grids),
        "test": len(data.test_grids),
    }

    input_mean, input_scale, output_mean, output_scale = (
        torch.from_numpy(values) for values in data.training_statistics(
            cancellation_check=lambda: _cancel(context, "cnn_statistics_chunk"),
        )
    )
    config = CNNFieldConfig(
        in_channels=data.in_channels, n_outputs=data.n_outputs,
        channels=parameters["channels"], kernel_size=parameters["kernel_size"],
    )
    model = CNNFieldEncoder(config).to(device)
    lineage = None
    if "incremental" in parameters:
        from dsnnml.service.cnn_incremental import load_parent

        inherited, lineage = load_parent(context, parameters, model, dataset_sha256)
        input_mean, input_scale, output_mean, output_scale = inherited
    optimizer = torch.optim.Adam(model.parameters(), lr=parameters["lr"])
    generator = torch.Generator().manual_seed(parameters["seed"])
    class TrainingPairs:
        def __len__(self):
            return len(data.train_grids)

        def __getitem__(self, index):
            # Own each batch row before PyTorch receives read-only mapped data.
            return (np.array(data.train_grids[index], copy=True),
                    np.array(data.train_targets[index], copy=True))

    loader = DataLoader(
        TrainingPairs(),
        batch_size=parameters["batch_size"], shuffle=True, generator=generator,
    )
    channel_mean = input_mean.to(device).reshape(1, -1, 1, 1)
    channel_scale = input_scale.to(device).reshape(1, -1, 1, 1)
    target_mean, target_scale = output_mean.to(device), output_scale.to(device)

    def normalized(batch_x, batch_y):
        x = (batch_x.to(device) - channel_mean) / channel_scale
        y = (batch_y.to(device) - target_mean) / target_scale
        if not torch.isfinite(x).all() or not torch.isfinite(y).all():
            raise ValueError("CNN normalized inputs or targets are not finite")
        return x, y

    batch_interval = parameters.get("checkpoint_interval_batches", 0)
    granularity = "completed_batch" if batch_interval else "completed_epoch"
    batch_progress = None
    history, best_state = [], None
    best_epoch, best_val = 0, float("inf")
    completed_epoch = 0
    fingerprint = _training_fingerprint(context, parameters, dataset_sha256)
    normalization_state = {
        "input_mean": input_mean, "input_scale": input_scale,
        "output_mean": output_mean, "output_scale": output_scale,
    }
    resume_store = RunCheckpointStore(
        workspace / "checkpoints" / "in_progress", component=context.component,
        node_id=context.node_id, execution_fingerprint=context.execution_fingerprint,
        run_id=runtime.run_id, checkpoint_index=CheckpointIndex(workspace.parent),
    )
    resume_payload, resume_status, resume_source_job_id = _resume_payload(
        resume_store, runtime, local_only=require_completed or required_progress is not None)
    if resume_payload is not None:
        if (
            resume_payload.get("training_fingerprint") != fingerprint
            or resume_payload.get("dataset_sha256") != dataset_sha256
        ):
            resume_status = "checkpoint_training_fingerprint_mismatch"
        elif (
            resume_payload.get("training_device_type") != device.type
            or resume_payload.get("training_device_index") != device.index
            or (device.type == "cuda" and type(resume_payload.get("training_device_index")) is not int)
        ):
            resume_status = "checkpoint_device_mismatch"
        else:
            initial_model = _cpu_state(model.state_dict())
            initial_rng = torch.get_rng_state()
            initial_cuda_rng = torch.cuda.get_rng_state(device) if device.type == "cuda" else None
            try:
                completed_epoch, history, best_epoch, best_val = _validate_epoch_state(
                    resume_payload, model, optimizer, normalization_state, parameters,
                    split_sizes["train"], device,
                )
                model.load_state_dict(resume_payload["model_state_dict"])
                optimizer.load_state_dict(resume_payload["optimizer_state_dict"])
                generator.set_state(resume_payload["data_loader_generator_state"])
                torch.set_rng_state(resume_payload["torch_rng_state"])
                if device.type == "cuda":
                    torch.cuda.set_rng_state(resume_payload["cuda_rng_state"], device)
                best_state = _cpu_state(resume_payload["best_state_dict"])
                batch_progress = _cpu_state(resume_payload.get("batch_progress"))
            except (KeyError, TypeError, ValueError, RuntimeError, AttributeError, IndexError):
                # Any partially applied state must disappear before fresh training.
                model.load_state_dict(initial_model)
                optimizer = torch.optim.Adam(model.parameters(), lr=parameters["lr"])
                generator.manual_seed(parameters["seed"])
                torch.set_rng_state(initial_rng)
                if device.type == "cuda":
                    torch.cuda.set_rng_state(initial_cuda_rng, device)
                completed_epoch, history, best_state = 0, [], None
                best_epoch, best_val = 0, float("inf")
                batch_progress = None
                resume_status = "checkpoint_state_invalid"
    if completed_epoch == 0 and batch_progress is None:
        resume_source_job_id = ""
    if require_completed and completed_epoch != parameters["epochs"]:
        raise ValueError("selected CNN candidate requires its verified final epoch; retraining is forbidden")
    resume_info = {
        "resumed_from_epoch": completed_epoch, "resume_status": resume_status,
        "resume_source_job_id": resume_source_job_id,
    }
    if batch_interval:
        resume_info["resumed_from_batch"] = math.ceil(batch_progress["cursor"] / parameters["batch_size"]) if batch_progress else 0
    if required_progress is not None and (
            resume_status != "restored" or required_progress != (completed_epoch, resume_info.get("resumed_from_batch", 0))):
        raise ValueError("HPO candidate requires its verified training progress; retraining is forbidden")

    def save_progress(epoch, progress=None):
        payload = {
            "total_epochs": parameters["epochs"], "training_contract": _training_contract(parameters),
            "training_fingerprint": fingerprint, "dataset_sha256": dataset_sha256,
            "training_device_type": device.type, "training_device_index": device.index,
            "parameters": parameters, "model_state_dict": _cpu_state(model.state_dict()),
            "optimizer_state_dict": _cpu_state(optimizer.state_dict()),
            "best_state_dict": _cpu_state(best_state), "best_epoch": best_epoch,
            "best_val_loss": best_val, "history": [dict(item) for item in history],
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state": torch.cuda.get_rng_state(device) if device.type == "cuda" else None,
            "data_loader_generator_state": generator.get_state(),
            **_cpu_state(normalization_state),
        }
        if batch_interval:
            payload["batch_progress"] = _cpu_state(progress)
            resume_store.save(payload, completed_epoch=epoch,
                completed_batches=math.ceil(progress["cursor"] / parameters["batch_size"]) if progress else 0)
        else:
            resume_store.save(payload, completed_epoch=epoch)
        if checkpoint_observer is not None:
            checkpoint_observer()

    def training_batches():
        if not batch_interval:
            yield from loader
            return
        for start in range(batch_progress["cursor"], split_sizes["train"], parameters["batch_size"]):
            indices = batch_progress["permutation"][start:start + parameters["batch_size"]].numpy()
            yield (torch.from_numpy(np.array(data.train_grids[indices], copy=True)),
                   torch.from_numpy(np.array(data.train_targets[indices], copy=True)))

    _cancel(context, "cnn_before_training")
    with TrainingLogger(
        workspace / "events.jsonl", job_id=runtime.run_id, subject_id=runtime.run_id,
        mode="a",
        context={"stage_id": context.stage_id, "node_id": context.node_id,
                 "component": context.component},
    ) as log:
        log.run_start(
            epochs=parameters["epochs"], lr=parameters["lr"], device=str(device),
            num_params=sum(parameter.numel() for parameter in model.parameters()),
            output_variables=parameters["output_variables"],
            model_selection="minimum_validation_standardized_mse", resume_supported=True,
            resume_granularity=granularity, **resume_info,
        )
        # Completed-only HPO reads already own their checkpoint. Re-saving it
        # would rotate the generation pinned by the search progress journal.
        if (completed_epoch or batch_progress is not None) and not require_completed:
            # The new Run owns its validated recovery point even if its first
            # new batch or final-only export fails and source retention expires.
            save_progress(completed_epoch, batch_progress)
        for epoch in range(completed_epoch + 1, parameters["epochs"] + 1):
            model.train()
            if batch_interval and batch_progress is None:
                from dsnnml.training.cnn_batch_progress import start_epoch

                batch_progress = start_epoch(generator, split_sizes["train"])
            train_total = batch_progress["train_total"] if batch_progress else 0.0
            for batch_x, batch_y in training_batches():
                _cancel(context, "cnn_train_batch")
                x, y = normalized(batch_x, batch_y)
                optimizer.zero_grad()
                loss = torch.nn.functional.mse_loss(model(x), y)
                if not torch.isfinite(loss):
                    raise ValueError("CNN training loss became non-finite")
                loss.backward()
                optimizer.step()
                train_total += float(loss.detach()) * len(batch_x)
                if batch_interval:
                    batch_progress["cursor"] += len(batch_x)
                    batch_progress["train_total"] = train_total
                    batch_number = math.ceil(batch_progress["cursor"] / parameters["batch_size"])
                    if batch_number % batch_interval == 0 or batch_progress["cursor"] == split_sizes["train"]:
                        save_progress(epoch - 1, batch_progress)
                        _cancel(context, "cnn_batch_checkpoint_complete")
                _cancel(context, "cnn_after_train_batch")
            model.eval()
            validation_total = 0.0
            with torch.no_grad():
                for start in range(0, split_sizes["validation"], parameters["batch_size"]):
                    _cancel(context, "cnn_validation_batch")
                    stop = start + parameters["batch_size"]
                    batch_x = torch.from_numpy(np.array(data.validation_grids[start:stop], copy=True))
                    batch_y = torch.from_numpy(np.array(data.validation_targets[start:stop], copy=True))
                    x, y = normalized(batch_x, batch_y)
                    loss = torch.nn.functional.mse_loss(model(x), y)
                    if not torch.isfinite(loss):
                        raise ValueError("CNN validation loss became non-finite")
                    validation_total += float(loss) * len(batch_x)
            validation_loss = validation_total / split_sizes["validation"]
            record = {
                "epoch": epoch, "train_loss": train_total / split_sizes["train"],
                "val_loss": validation_loss, "lr": parameters["lr"],
            }
            history.append(record)
            if validation_loss < best_val:
                best_epoch, best_val = epoch, validation_loss
                best_state = _cpu_state(model.state_dict())
            save_progress(epoch)
            batch_progress = None
            log.epoch(record)
            _cancel(context, "cnn_epoch_complete")
        log.run_end(
            best_epoch=best_epoch, best_val_loss=best_val,
            resume_supported=True, **resume_info,
        )
    model.load_state_dict(best_state)
    model = model.cpu().eval()
    if selection_only:
        # Search candidates must never export or evaluate test targets. The
        # final epoch remains durable so only the selected candidate is delivered.
        return NodeExecutionResult(metrics={"best_val_loss": best_val},
            outputs={"best_epoch": best_epoch, "best_val_loss": best_val})

    class PhysicalGridRegressor(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.regressor = model
            self.register_buffer("input_mean", input_mean.reshape(1, -1, 1, 1))
            self.register_buffer("input_scale", input_scale.reshape(1, -1, 1, 1))
            self.register_buffer("output_mean", output_mean)
            self.register_buffer("output_scale", output_scale)

        def forward(self, grids):
            grids = grids.reshape(-1, data.in_channels, data.grid_height, data.grid_width)
            normalized_grids = (grids - self.input_mean) / self.input_scale
            return self.regressor(normalized_grids) * self.output_scale + self.output_mean

    export_model = PhysicalGridRegressor().eval()
    flat_width = data.in_channels * data.grid_height * data.grid_width
    model_path = runtime.workspace_path("onnx/blackbox_step.onnx")
    checkpoint_path = runtime.workspace_path("cnn/cnn_field.pt")
    report_path = runtime.workspace_path("cnn/report.json")
    base_card_path = runtime.workspace_path("cnn/card.json")
    root_card_path = runtime.workspace_path("card.json")
    with _staging_directory(workspace) as staging:
        temporary_model = staging / "model.onnx"
        _cancel(context, "cnn_before_export")
        torch.onnx.export(
            export_model, torch.zeros(1, flat_width), str(temporary_model),
            input_names=["grids"], output_names=["predictions"],
            dynamic_axes={"grids": {0: "batch"}, "predictions": {0: "batch"}},
            opset_version=17,
        )
        _cancel(context, "cnn_after_export")
        session = ort.InferenceSession(str(temporary_model), providers=["CPUExecutionProvider"])
        accumulator = RegressionAccumulator(parameters["output_variables"])
        for start in range(0, split_sizes["test"], parameters["batch_size"]):
            _cancel(context, "cnn_test_batch")
            batch = np.array(data.test_grids[start : start + parameters["batch_size"]], copy=True)
            flat = batch.reshape(len(batch), flat_width)
            with torch.no_grad():
                expected = export_model(torch.from_numpy(flat)).numpy()
            actual = session.run(None, {"grids": flat})[0]
            if actual.shape != (len(batch), data.n_outputs) or not np.isfinite(actual).all():
                raise ValueError("CNN exported model produced invalid predictions")
            if not np.allclose(actual, expected, rtol=1e-4, atol=1e-5):
                raise ValueError("CNN exported model does not match PyTorch predictions")
            accumulator.update(actual, data.test_targets[start : start + len(batch)])
            _cancel(context, "cnn_test_metrics_batch")
        # Release the session before temporary files are moved/deleted on Windows.
        del session
        if accumulator.sample_count != split_sizes["test"]:
            raise ValueError("CNN evaluation did not cover every test sample")
        measured, relative_l2 = accumulator.finalize()
        metrics = {name: float(getattr(measured, name)) for name in (
            "r2", "rmse", "mae", "mape", "max_error",
        )}
        metrics["relative_l2"] = relative_l2
        if not all(math.isfinite(value) for value in metrics.values()):
            raise ValueError("CNN physical evaluation metrics are not finite")
        normalization = {
            "applied": True, "source": "train_grids_and_train_targets_only", "std_ddof": 0,
            "input_mean": input_mean.tolist(), "input_scale": input_scale.tolist(),
            "output_mean": output_mean.tolist(), "output_scale": output_scale.tolist(),
            "input_axes": ["sample", "row", "column"], "output_axes": ["sample"],
            "near_zero_rule": "population std < 1e-6 uses scale=1",
        }
        training = {
            "mode": "supervised_grid_regression", "device": str(device),
            "epochs": parameters["epochs"], "batch_size": parameters["batch_size"],
            "seed": parameters["seed"], "lr": parameters["lr"],
            "best_epoch": best_epoch, "best_val_loss": best_val, "history": history,
            "loss": "standardized_target_mse", "split_sizes": split_sizes,
            "model_selection": "minimum_validation_standardized_mse", "resume_supported": True,
            "resume_granularity": granularity,
            "resume_device_policy": "same device type and CUDA index; incompatible states restart from epoch 1",
            **resume_info,
        }
        if batch_interval:
            training["checkpoint_interval_batches"] = batch_interval
            training["training_contract"] = _training_contract(parameters)
        if lineage is not None:
            training["incremental"] = lineage
        evaluation = {
            "source": "test_grids_only", "target_source": "test_targets",
            "runtime": "onnxruntime_cpu", "sample_count": split_sizes["test"],
            "dataset_version": dataset_version, "scope": "end_to_end",
            "metrics_accumulation": "float64",
            "summary": metrics, "per_variable": measured.per_variable,
            "onnx_parity": {"rtol": 1e-4, "atol": 1e-5, "passed": True},
        }
        assessment = None
        if lineage is not None and "assessment" in parameters["incremental"]:
            from dsnnml.service.candidate_assessment import assess_candidate

            assessment = assess_candidate(context, parameters, temporary_model)
            evaluation["candidate_assessment"] = assessment
            lineage["retention_regression_evaluated"] = True
        card = {
            "schema_version": "1.0", "generated_at": datetime.now(timezone.utc).isoformat(),
            "job_id": runtime.run_id, "subject_id": runtime.run_id,
            "subject_name": "CNN independent regular-grid regression",
            "architecture": context.component, "framework": f"PyTorch {torch.__version__}",
            "num_params": sum(parameter.numel() for parameter in model.parameters()),
            "input_variables": parameters["input_variables"],
            "output_variables": parameters["output_variables"],
            "normalization": normalization, "training": training, "evaluation": evaluation,
            "physics": {"enabled": False},
            "artifacts": {"onnx_step_model": str(model_path), "checkpoint": str(checkpoint_path),
                          "report": str(report_path), "event_log": str(workspace / "events.jsonl")},
            "extra": {
                "delivery_type": "grid_regression_model", "flatten_order": "NCHW_C_order",
                "input_shape": [None, data.in_channels, data.grid_height, data.grid_width],
                "onnx_input_shape": [None, flat_width], "onnx_output_shape": [None, data.n_outputs],
                "dynamic_axes": ["batch"], "dataset_sha256": dataset_sha256,
                "limitations": [
                    "Independent grid-to-target regression only; no feature-vector delivery",
                    "Epoch resume requires identical data, parameters, execution identity and device",
                    "Optional complete-batch resume; no FMU, PINN or component-composition contract",
                    "NPZ required-member uncompressed size <= 256 MiB; not a training RSS limit",
                    "Caller owns channel/target semantics, grid alignment and split independence",
                ],
            },
        }
        torch.save({
            "schema_version": "1.0", "kind": "inference_snapshot", "resume_supported": False,
            "component": context.component, "node_id": context.node_id,
            "execution_fingerprint": context.execution_fingerprint,
            "parameters": parameters, "config": vars(config), "state_dict": model.state_dict(),
            "input_mean": input_mean, "input_scale": input_scale,
            "output_mean": output_mean, "output_scale": output_scale,
            "best_epoch": best_epoch, "best_val_loss": best_val, "dataset_sha256": dataset_sha256,
        }, staging / "checkpoint.pt")
        report = {"schema_version": "1.0", "component": context.component,
                  "source_artifact": artifact.to_dict(), "parameters": parameters,
                  "normalization": normalization, "training": training, "evaluation": evaluation}
        for name, content in (("report.json", report), ("base-card.json", card), ("card.json", card)):
            (staging / name).write_text(
                json.dumps(content, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8",
            )
        output = ArtifactRef(
            artifact_id=f"{runtime.run_id}:{context.node_id}:predictions", uri=model_path.as_uri(),
            kind="model", format="onnx", checksum=f"sha256:{_sha256(temporary_model, context)}",
            version="1.0", metadata={"component": context.component, "input_dim": flat_width,
                                     "output_dim": data.n_outputs, "flatten_order": "NCHW_C_order"},
        )
        output.validate()
        summary = {
            **metrics, "component": context.component, "delivery_type": "grid_regression_model",
            "onnx_step_model": str(model_path), "best_epoch": best_epoch, "best_val_loss": best_val,
            "sample_count": split_sizes["test"], "dataset_version": dataset_version,
            "split_sizes": split_sizes, "resume_supported": True,
            "resume_granularity": granularity, **resume_info,
        }
        result = NodeExecutionResult(
            metrics=metrics, outputs={"summary": summary}, output_artifacts={"predictions": output},
            artifacts={"model": str(model_path), "checkpoint": str(checkpoint_path),
                       "report": str(report_path), "base_card": str(base_card_path)},
        )
        if lineage is not None:
            summary["incremental"] = lineage
        if assessment is not None:
            summary["candidate_assessment"] = assessment
        _publish([
            (staging / "checkpoint.pt", checkpoint_path), (staging / "report.json", report_path),
            (staging / "base-card.json", base_card_path), (staging / "card.json", root_card_path),
            (temporary_model, model_path),
        ], context)
        if runtime.metadata.get("defer_cnn_checkpoint_cleanup") is not True:
            try:
                resume_store.clear()
            except Exception as error:
                # Delivery is already committed: a failed advisory cleanup
                # must neither report failed training nor remove source Runs.
                _LOGGER.warning("CNN epoch checkpoint cleanup failed for %s: %s", runtime.run_id, error)
        return result
