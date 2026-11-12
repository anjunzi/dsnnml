"""Strict FieldSurrogate inference evidence, not candidate parent admission."""

import copy
import math
import os
import re
import uuid
from dataclasses import fields
from pathlib import Path

import torch

from dsnnml.models.field_surrogate import FieldSurrogate, FieldSurrogateConfig
from dsnnml.models.reduction import PODReducer, PODReducerConfig, RBFLifter, RBFLifterConfig
from dsnnml.training.field_candidate_identity import (
    field_coordinate_identity,
    field_training_evidence,
    validate_field_training_evidence,
)

MAX_FIELD_MODEL_ELEMENTS = 8_000_000
_KEYS = {"schema_version", "kind", "component", "node_id", "execution_fingerprint", "config", "pod_config",
         "rbf_config", "rbf_shape_parameter", "state_dict", "fit_report", "history", "best_epoch", "training_evidence"}


def _model(config, pod_config, rbf_config):
    return FieldSurrogate(FieldSurrogateConfig(**copy.deepcopy(config)),
                          PODReducer(PODReducerConfig(**copy.deepcopy(pod_config))),
                          RBFLifter(RBFLifterConfig(**copy.deepcopy(rbf_config))))


def validate_field_snapshot(payload, *, node_id, execution_fingerprint, check=lambda: None):
    """Validate first, then return an independent CPU inference model.

    No fitting, file reads, optimizer restoration, or source authentication.
    Decoding and service-owned artifact pinning belong to the caller.
    """
    check()
    if (not isinstance(node_id, str) or not node_id or node_id.strip() != node_id
            or not isinstance(execution_fingerprint, str) or re.fullmatch("[0-9a-f]{64}", execution_fingerprint) is None
            or not isinstance(payload, dict) or set(payload) != _KEYS
            or payload["schema_version"] != "2.0" or payload["kind"] != "inference_snapshot"
            or payload["component"] != "FieldSurrogate" or payload["node_id"] != node_id
            or payload["execution_fingerprint"] != execution_fingerprint):
        raise ValueError("invalid FieldSurrogate snapshot schema or identity")
    config, pod_config, rbf_config = (payload[key] for key in ("config", "pod_config", "rbf_config"))
    for value, cls in ((config, FieldSurrogateConfig), (pod_config, PODReducerConfig), (rbf_config, RBFLifterConfig)):
        if not isinstance(value, dict) or set(value) != {item.name for item in fields(cls)}:
            raise ValueError("invalid FieldSurrogate configuration keys")
    if (any(type(config[key]) is not int or not 1 <= config[key] <= MAX_FIELD_MODEL_ELEMENTS
            for key in ("cond_dim", "pod_modes", "coarse_dim", "dense_dim", "coord_dim", "n_vars", "seq_len"))
            or not isinstance(config["hidden_dims"], list) or not 1 <= len(config["hidden_dims"]) <= 32
            or any(type(value) is not int or not 1 <= value <= 4096 for value in config["hidden_dims"])
            or type(config["dropout"]) is not float or not 0 <= config["dropout"] < 1
            or type(payload["rbf_shape_parameter"]) is not float
            or not math.isfinite(payload["rbf_shape_parameter"]) or payload["rbf_shape_parameter"] <= 0):
        raise ValueError("invalid bounded FieldSurrogate architecture")
    evidence = payload["training_evidence"]
    train_rows = validate_field_training_evidence(evidence, config, stride=evidence.get("stride") if isinstance(evidence, dict) else None)
    expected_pod = {"field_dim": config["coarse_dim"], "n_modes": config["pod_modes"], "field_variables": config["field_variables"]}
    expected_rbf = {"source_dim": evidence["coarse_nodes"], "target_dim": evidence["dense_nodes"],
                    "coord_dim": config["coord_dim"], "field_variables": config["field_variables"]}
    if (pod_config != expected_pod or rbf_config != expected_rbf or config["pod_modes"] > min(train_rows, config["coarse_dim"])
            or any(type(pod_config[key]) is not int for key in ("field_dim", "n_modes"))
            or any(type(rbf_config[key]) is not int for key in ("source_dim", "target_dim", "coord_dim"))):
        raise ValueError("FieldSurrogate submodel dimensions disagree")
    state = payload["state_dict"]
    if not isinstance(state, dict) or not state:
        raise ValueError("invalid FieldSurrogate state")
    total = 0
    for value in state.values():
        check()
        if not isinstance(value, torch.Tensor) or value.device.type != "cpu" or value.dtype != torch.float32 or value.layout != torch.strided:
            raise ValueError("FieldSurrogate snapshot requires CPU float32 tensors")
        total += value.numel()
        if total > MAX_FIELD_MODEL_ELEMENTS:
            raise ValueError("FieldSurrogate snapshot tensor budget exceeded")
        if not torch.isfinite(value).all():
            raise ValueError("FieldSurrogate snapshot requires finite tensors")
    with torch.device("meta"):
        expected = _model(config, pod_config, rbf_config).state_dict()
    if (set(state) != set(expected) or sum(value.numel() for value in expected.values()) > MAX_FIELD_MODEL_ELEMENTS
            or any(state[key].shape != value.shape for key, value in expected.items())):
        raise ValueError("FieldSurrogate tensor keys/shapes exceed architecture contract")
    for name in ("lstm.input_std", "lstm.output_std"):
        if not (state[name] >= 1e-6).all():
            raise ValueError("invalid FieldSurrogate normalization scale")
    basis = state["pod.basis"]
    for start in range(0, config["pod_modes"], 64):
        check()
        stop = min(start + 64, config["pod_modes"])
        gram = basis.T @ basis[:, start:stop]
        reference = torch.zeros_like(gram)
        reference[torch.arange(start, stop), torch.arange(stop - start)] = 1
        if not torch.allclose(gram, reference, rtol=1e-4, atol=1e-4):
            raise ValueError("FieldSurrogate POD basis must be orthonormal")
    spatial = field_coordinate_identity(state["rbf.source_coords"].numpy(), state["rbf.target_coords"].numpy(),
        condition_variables=config["cond_variables"], field_variables=config["field_variables"], check=check)
    if spatial != evidence["dataset_fingerprint"]["spatial_sha256"]:
        raise ValueError("FieldSurrogate coordinates disagree with training evidence")
    report = payload["fit_report"]
    report_keys = {"cond_dim", "pod_modes", "coarse_dim", "dense_dim", "n_snapshots", "pod_energy_captured", "rbf_loocv_error"}
    explained = state["pod.explained_var"]
    if (not isinstance(report, dict) or set(report) != report_keys
            or any(type(report[key]) is not int or report[key] != config[key] for key in ("cond_dim", "pod_modes", "coarse_dim", "dense_dim"))
            or type(report["n_snapshots"]) is not int or report["n_snapshots"] != train_rows
            or any(type(report[key]) is not float or not math.isfinite(report[key]) or report[key] < 0 for key in ("pod_energy_captured", "rbf_loocv_error"))
            or not (explained >= 0).all() or not (explained <= 1.00001).all()
            or report["pod_energy_captured"] > 1.00001
            or not math.isclose(float(explained.sum()), report["pod_energy_captured"], rel_tol=1e-5, abs_tol=1e-6)):
        raise ValueError("invalid FieldSurrogate fit report")
    history = payload["history"]
    if not isinstance(history, list) or not 1 <= len(history) <= 100000:
        raise ValueError("invalid FieldSurrogate history")
    for epoch, row in enumerate(history, 1):
        if (not isinstance(row, dict) or set(row) != {"epoch", "train_loss", "val_loss", "lr"}
                or type(row["epoch"]) is not int or row["epoch"] != epoch
                or any(type(row[key]) is not float or not math.isfinite(row[key]) or row[key] < 0 for key in ("train_loss", "val_loss", "lr"))
                or row["lr"] <= 0):
            raise ValueError("invalid FieldSurrogate epoch record")
    if type(payload["best_epoch"]) is not int or payload["best_epoch"] != min(range(len(history)), key=lambda i: history[i]["val_loss"]) + 1:
        raise ValueError("FieldSurrogate best epoch disagrees with validation history")
    check()
    with torch.random.fork_rng(devices=[]):
        model = _model(config, pod_config, rbf_config)
    model.load_state_dict(state)
    model.rbf.c = payload["rbf_shape_parameter"]
    return model.eval()


def save_field_snapshot(path, model, fit_report, arrays, history, best_epoch, *, stride, node_id,
                        execution_fingerprint, check=lambda: None):
    """Save ordinary fitted evidence atomically; inherited models use a future distinct policy."""
    check()
    config = copy.deepcopy(vars(model.config))
    evidence = field_training_evidence(arrays, sequence_length=config["seq_len"], stride=stride,
        condition_variables=config["cond_variables"], field_variables=config["field_variables"], check=check)
    if sum(value.numel() for value in model.state_dict().values()) > MAX_FIELD_MODEL_ELEMENTS:
        raise ValueError("FieldSurrogate snapshot tensor budget exceeded")
    state = {key: value.detach().cpu().clone() for key, value in model.state_dict().items()}
    count = validate_field_training_evidence(evidence, config, stride=stride)
    conditions = torch.from_numpy(arrays["conditions"][:count].copy())
    coarse = torch.from_numpy(arrays["coarse_fields"][:count].copy())
    coefficients = (coarse - state["pod.field_mean"]) @ state["pod.basis"]
    expected = {"pod.field_mean": coarse.mean(0), "lstm.input_mean": conditions.mean(0),
                "lstm.input_std": conditions.std(0).clamp_min(1e-6), "lstm.output_mean": coefficients.mean(0),
                "lstm.output_std": coefficients.std(0).clamp_min(1e-6)}
    if any(not torch.allclose(state[key], value, rtol=1e-5, atol=1e-6) for key, value in expected.items()):
        raise ValueError("FieldSurrogate ordinary fitting/scaling evidence differs from actual training rows")
    payload = {"schema_version": "2.0", "kind": "inference_snapshot", "component": "FieldSurrogate",
               "node_id": node_id, "execution_fingerprint": execution_fingerprint, "config": config,
               "pod_config": copy.deepcopy(vars(model.pod.config)), "rbf_config": copy.deepcopy(vars(model.rbf.config)),
               "rbf_shape_parameter": float(model.rbf.c), "state_dict": state, "fit_report": copy.deepcopy(fit_report),
               "history": copy.deepcopy(history), "best_epoch": best_epoch, "training_evidence": evidence}
    validate_field_snapshot(payload, node_id=node_id, execution_fingerprint=execution_fingerprint, check=check)
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_name("." + path.name + "." + uuid.uuid4().hex + ".tmp")
    try:
        torch.save(payload, temporary)
        check()
        os.replace(temporary, path)
    finally:
        temporary.unlink(missing_ok=True)
    return path
