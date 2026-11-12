"""Internal final-model artifact; not a resume checkpoint or public upload format.

The caller owns the destination Run directory and supplies the expected execution
fingerprint and digest on load. No optimizer or unfinished-training state lives
here. Production adapters must additionally enforce their existing path boundary.
"""

from __future__ import annotations

import hashlib
import io
import math
import os
import re
import uuid
import zipfile
from pathlib import Path

import torch

from dsnnml.domain.temporal_design import bind_temporal_definitions, model_temporal_definitions
from dsnnml.models.reduction import PODReducer, PODReducerConfig
from dsnnml.models.temporal_field import TemporalFieldPredictor
from dsnnml.training.temporal_field_data import _names
from dsnnml.training.temporal_field_training import (
    TemporalFieldFit,
    TemporalProjection,
    basis_identity,
    temporal_source_identity,
)

MAX_ARTIFACT_BYTES = 128 * 1024 * 1024
MAX_MODEL_ELEMENTS = 8_000_000
_SCHEMA = "same-grid-temporal-final-v2"
_JOINT_SCHEMA = "joint-temporal-final-v1"
JOINT_CANDIDATE_SCHEMA = "joint-temporal-candidate-final-v1"
_PROJECTION_SCHEMA = "same-grid-temporal-projection-v1"


def _identity(node_id, fingerprint):
    if not isinstance(node_id, str) or not node_id.strip() or node_id != node_id.strip():
        raise ValueError("node_id must be nonempty and trimmed")
    if not isinstance(fingerprint, str) or not re.fullmatch("[0-9a-f]{64}", fingerprint):
        raise ValueError("execution_fingerprint must be a SHA-256 digest")


def _final_payload(fit, *, node_id, execution_fingerprint):
    _identity(node_id, execution_fingerprint)
    model = fit.model
    if basis_identity(model.pod, field_variables=fit.field_variables,
                      point_ids=fit.point_ids) != fit.basis_identity:
        raise ValueError("cannot save a modified POD basis")
    config = model.network.config
    payload = {
        "schema": _SCHEMA, "node_id": node_id, "execution_fingerprint": execution_fingerprint,
        "field_variables": list(fit.field_variables), "point_ids": list(fit.point_ids),
        "basis_identity": fit.basis_identity, "time_step": fit.time_step,
        "source_identity": fit.source_identity,
        "sequence_length": model.sequence_length, "n_modes": model.pod.config.n_modes,
        "hidden_dims": list(config.hidden_dims), "dropout": config.dropout,
        "state_dict": {name: value.detach().cpu().clone() for name, value in model.state_dict().items()},
        "history": fit.history, "best_epoch": fit.best_epoch, "pod_report": fit.pod_report,
    }
    if hasattr(model, "decoder_hidden"):
        payload.update(schema=_JOINT_SCHEMA, decoder_hidden=model.decoder_hidden)
    definitions = model_temporal_definitions(model)
    if definitions:
        payload["component_definitions"] = definitions
    return payload


def save_temporal_field(fit, path, *, node_id, execution_fingerprint, data=None):
    """Atomically save newly fitted inference state with actual source evidence."""
    payload = _final_payload(fit, node_id=node_id, execution_fingerprint=execution_fingerprint)
    if payload["schema"] == _SCHEMA:
        from dsnnml.training.temporal_candidate_identity import temporal_training_evidence

        evidence = temporal_training_evidence(data)
    else:
        from dsnnml.training.joint_candidate_identity import joint_training_evidence

        evidence = joint_training_evidence(data)
    if (fit.source_identity != evidence["source_identity"]
            or tuple(data.field_variables) != fit.field_variables or tuple(data.point_ids) != fit.point_ids
            or data.plans["train"].sequence_length != fit.model.sequence_length
            or not math.isclose(float(data.times[1] - data.times[0]), fit.time_step, rel_tol=1e-6)):
        raise ValueError("temporal training evidence does not match fitted model source")
    payload["training_evidence"] = evidence
    # Validate the same structure that a separate worker will consume before
    # publishing anything. Model construction preserves the caller's RNG state.
    _restore(payload, node_id=node_id, execution_fingerprint=execution_fingerprint)
    return _save_payload(payload, path)


def save_temporal_candidate(result, parent, parent_evidence, data, path, *, node_id, execution_fingerprint):
    """Save inherited inference, never relabel frozen scales as newly fitted.

    Parent ownership and candidate lineage are established by the service. This
    validates numerical freezing and actual candidate data before atomic publish.
    """
    from dsnnml.training.temporal_candidate import TemporalCandidateFit
    from dsnnml.training.temporal_candidate_identity import temporal_inherited_evidence

    if not isinstance(result, TemporalCandidateFit):
        raise ValueError("temporal candidate final artifact requires a candidate fit")
    evidence = temporal_inherited_evidence(parent, parent_evidence, data)
    if (result.dataset_fingerprint != evidence["dataset_fingerprint"]
            or result.parent_identity != evidence["frozen_parent"]["parent_identity"]
            or result.normalization_policy != evidence["normalization_policy"]
            or tuple(data.point_ids) != parent.point_ids or tuple(data.field_variables) != parent.field_variables
            or not math.isclose(float(data.times[1] - data.times[0]), parent.time_step, rel_tol=1e-6)
            or result.model.sequence_length != parent.model.sequence_length
            or vars(result.model.network.config) != vars(parent.model.network.config)):
        raise ValueError("temporal candidate final data or architecture mismatch")
    fixed = dict(parent.model.named_buffers())
    actual = dict(result.model.named_buffers())
    if set(fixed) != set(actual) or any(not torch.equal(value.detach().cpu(), actual[key].detach().cpu())
                                       for key, value in fixed.items()):
        raise ValueError("temporal candidate changed frozen parent buffers")
    fit = TemporalFieldFit(result.model, result.history, result.best_epoch, parent.basis_identity,
                            parent.pod_report, parent.field_variables, parent.point_ids, parent.time_step,
                            evidence["source_identity"])
    payload = _final_payload(fit, node_id=node_id, execution_fingerprint=execution_fingerprint)
    payload["training_evidence"] = evidence
    _restore(payload, node_id=node_id, execution_fingerprint=execution_fingerprint)
    return _save_payload(payload, path)


def _save_payload(payload, path):
    path = Path(path)
    temporary = path.with_name(f".{path.name}.{uuid.uuid4().hex}.tmp")
    try:
        torch.save(payload, temporary)
        if temporary.stat().st_size > MAX_ARTIFACT_BYTES:
            raise ValueError("temporal final artifact exceeds its size budget")
        digest = hashlib.sha256(temporary.read_bytes()).hexdigest()
        os.replace(temporary, path)
    finally:
        if temporary.exists():
            temporary.unlink()
    return digest


def load_temporal_field_model(path, *, sha256, node_id, execution_fingerprint):
    """Verify size and digest before restricted deserialization, always on CPU.

    Only algorithm-service-generated artifacts are supported. Byte limits are
    defense in depth, not a promise to safely deserialize arbitrary user uploads.
    """
    _identity(node_id, execution_fingerprint)
    payload = _load_payload(path, sha256)
    if isinstance(payload, dict) and payload.get("schema") == JOINT_CANDIDATE_SCHEMA:
        from dsnnml.service.joint_snapshot import validate_joint_snapshot

        return validate_joint_snapshot(payload, node_id=node_id, execution_fingerprint=execution_fingerprint)
    return _restore(payload, node_id=node_id, execution_fingerprint=execution_fingerprint)


def _load_payload(path, sha256):
    if not isinstance(sha256, str) or not re.fullmatch("[0-9a-f]{64}", sha256):
        raise ValueError("sha256 must be a SHA-256 digest")
    with Path(path).open("rb") as stream:
        raw = stream.read(MAX_ARTIFACT_BYTES + 1)
    if len(raw) > MAX_ARTIFACT_BYTES:
        raise ValueError("temporal final artifact exceeds its size budget")
    if hashlib.sha256(raw).hexdigest() != sha256:
        raise ValueError("temporal final artifact digest mismatch")
    buffer = io.BytesIO(raw)
    with zipfile.ZipFile(buffer) as archive:
        if sum(item.file_size for item in archive.infolist()) > MAX_ARTIFACT_BYTES:
            raise ValueError("temporal final artifact exceeds its uncompressed size budget")
    buffer.seek(0)
    return torch.load(buffer, map_location="cpu", weights_only=True)


def save_temporal_projection(projection, data, path, *, node_id, execution_fingerprint):
    """Publish a completed POD stage, never an unfinished training checkpoint."""
    _identity(node_id, execution_fingerprint)
    payload = {
        "schema": _PROJECTION_SCHEMA, "node_id": node_id, "execution_fingerprint": execution_fingerprint,
        "source_identity": projection.source_identity, "basis_identity": projection.basis_identity,
        "n_modes": projection.pod.config.n_modes, "report": projection.report,
        "state_dict": {key: value.detach().cpu().clone() for key, value in projection.pod.state_dict().items()},
    }
    if hasattr(projection.pod, "component_definition"):
        payload["component_definition"] = projection.pod.component_definition
    _restore_projection(payload, data, node_id=node_id, execution_fingerprint=execution_fingerprint)
    return _save_payload(payload, path)


def load_temporal_projection(path, data, *, sha256, node_id, execution_fingerprint):
    """Recover a verified POD stage against the already validated source dataset."""
    _identity(node_id, execution_fingerprint)
    return _restore_projection(_load_payload(path, sha256), data, node_id=node_id,
                                execution_fingerprint=execution_fingerprint)


def _restore_projection(payload, data, *, node_id, execution_fingerprint):
    if not isinstance(payload, dict) or payload.get("schema") != _PROJECTION_SCHEMA:
        raise ValueError("unsupported temporal projection schema")
    if payload.get("node_id") != node_id or payload.get("execution_fingerprint") != execution_fingerprint:
        raise ValueError("temporal projection execution identity mismatch")
    if payload.get("source_identity") != temporal_source_identity(data):
        raise ValueError("temporal projection source identity mismatch")
    dimension = data.flat_fields.shape[1]
    rank = payload.get("n_modes")
    train = data.plans["train"]
    if type(rank) is not int or not 1 <= rank <= min(dimension, train.stop - train.start):
        raise ValueError("invalid temporal projection rank")
    if dimension * (rank + 1) + rank > MAX_MODEL_ELEMENTS:
        raise ValueError("temporal projection exceeds allocation budget")
    state = payload.get("state_dict")
    shapes = {"field_mean": (dimension,), "basis": (dimension, rank), "explained_var": (rank,)}
    if not isinstance(state, dict) or set(state) != set(shapes) or any(
        not isinstance(state[name], torch.Tensor) or state[name].dtype != torch.float32
        or tuple(state[name].shape) != shape or not torch.isfinite(state[name]).all()
        for name, shape in shapes.items()
    ):
        raise ValueError("invalid temporal projection tensor state")
    report = payload.get("report")
    if (not isinstance(report, dict) or report.get("field_dim") != dimension
            or report.get("n_modes") != rank or report.get("n_snapshots") != train.stop - train.start):
        raise ValueError("invalid temporal projection report")
    pod = PODReducer(PODReducerConfig(dimension, rank, list(data.field_variables)))
    pod.load_state_dict(state, strict=True)
    if "component_definition" in payload:
        from dsnnml.domain.pod_identity import validate_pod_identity

        pod.component_definition = validate_pod_identity({"config": vars(pod.config),
            "component_definition": payload["component_definition"]})
    if basis_identity(pod, field_variables=data.field_variables, point_ids=data.point_ids) != payload.get("basis_identity"):
        raise ValueError("temporal projection basis identity mismatch")
    return TemporalProjection(pod, report, payload["source_identity"], payload["basis_identity"])


def _restore(payload, *, node_id, execution_fingerprint):
    if not isinstance(payload, dict) or payload.get("schema") not in (_SCHEMA, _JOINT_SCHEMA, JOINT_CANDIDATE_SCHEMA):
        raise ValueError("unsupported temporal final artifact schema")
    joint = payload["schema"] in {_JOINT_SCHEMA, JOINT_CANDIDATE_SCHEMA}
    if payload.get("node_id") != node_id or payload.get("execution_fingerprint") != execution_fingerprint:
        raise ValueError("temporal final artifact execution identity mismatch")
    variables = _names(payload.get("field_variables"), "field_variables")
    points = _names(payload.get("point_ids"), "point_ids")
    field_dim = len(variables) * len(points)
    rank, sequence = payload.get("n_modes"), payload.get("sequence_length")
    hidden = payload.get("hidden_dims")
    if type(rank) is not int or not 1 <= rank <= field_dim:
        raise ValueError("invalid temporal artifact rank")
    if type(sequence) is not int or not 1 <= sequence <= 1_000_000:
        raise ValueError("invalid temporal artifact sequence length")
    if not isinstance(hidden, list) or not hidden or any(type(size) is not int or size < 1 for size in hidden):
        raise ValueError("invalid temporal artifact hidden dimensions")
    # Bound allocation before constructing a model from serialized dimensions.
    elements, previous = field_dim * (rank + 1) + 5 * rank, rank
    for size in hidden:
        elements += 4 * size * (previous + size + 2)
        previous = size
    elements += previous * rank + rank
    if joint:
        decoder_hidden = payload.get("decoder_hidden")
        if type(decoder_hidden) is not int or not 1 <= decoder_hidden <= 256:
            raise ValueError("invalid joint decoder dimensions")
        elements += (rank + 1) * decoder_hidden + (decoder_hidden + 2) * field_dim
    if elements > MAX_MODEL_ELEMENTS:
        raise ValueError("temporal artifact model exceeds its allocation budget")
    for name, upper in (("dropout", 1), ("time_step", float("inf"))):
        value = payload.get(name)
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
            raise ValueError(f"invalid temporal artifact {name}")
        if not (0 <= value < upper) or (name == "time_step" and value == 0):
            raise ValueError(f"invalid temporal artifact {name}")
    state = payload.get("state_dict")
    if not isinstance(state, dict) or not state or any(
        not isinstance(value, torch.Tensor) or value.dtype != torch.float32
        or not torch.isfinite(value).all() for value in state.values()
    ):
        raise ValueError("invalid temporal artifact tensor state")
    if sum(value.numel() for value in state.values()) > MAX_MODEL_ELEMENTS:
        raise ValueError("temporal artifact tensor state exceeds its allocation budget")
    with torch.random.fork_rng(devices=[]):
        pod = PODReducer(PODReducerConfig(field_dim, rank, list(variables)))
        model_type, extra = TemporalFieldPredictor, {}
        if joint:
            from dsnnml.models.joint_temporal import JointTemporalField

            model_type, extra = JointTemporalField, {"decoder_hidden": decoder_hidden}
        model = model_type(pod, sequence_length=sequence, hidden_dims=hidden,
                                       coefficient_mean=[0.0] * rank, coefficient_scale=[1.0] * rank,
                                       dropout=payload["dropout"], **extra)
    expected = model.state_dict()
    if set(state) != set(expected) or any(state[name].shape != expected[name].shape for name in expected):
        raise ValueError("temporal artifact tensor keys or dimensions mismatch")
    model.load_state_dict(state, strict=True)
    if "component_definitions" in payload:
        if payload["schema"] != _SCHEMA:
            raise ValueError("derived definitions are not supported by joint temporal models")
        bind_temporal_definitions(model, payload["component_definitions"])
    if hasattr(model, "field_scale") and not (model.field_scale > 0).all():
        raise ValueError("joint field scale must be positive")
    for prefix in ("input", "output"):
        if not (getattr(model.network, prefix + "_std") > 0).all():
            raise ValueError("temporal artifact normalization scale must be positive")
    if not torch.equal(model.network.input_mean, model.network.output_mean) or not torch.equal(
        model.network.input_std, model.network.output_std
    ):
        raise ValueError("temporal artifact input and output normalization must match")
    if basis_identity(pod, field_variables=variables, point_ids=points) != payload.get("basis_identity"):
        raise ValueError("temporal artifact POD basis identity mismatch")
    history, best_epoch = payload.get("history"), payload.get("best_epoch")
    if not isinstance(history, list) or not history or type(best_epoch) is not int or not 1 <= best_epoch <= len(history):
        raise ValueError("invalid temporal artifact training history")
    for epoch, row in enumerate(history, 1):
        if not isinstance(row, dict) or type(row.get("epoch")) is not int or row["epoch"] != epoch:
            raise ValueError("invalid temporal artifact epoch history")
        for key in ("train_loss", "val_loss"):
            value = row.get(key)
            if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or value < 0:
                raise ValueError("invalid temporal artifact loss history")
    if best_epoch != min(range(len(history)), key=lambda index: history[index]["val_loss"]) + 1:
        raise ValueError("temporal artifact best epoch disagrees with validation history")
    report = payload.get("pod_report")
    if not isinstance(report, dict) or report.get("field_dim") != field_dim or report.get("n_modes") != rank:
        raise ValueError("invalid temporal artifact POD report")
    source_identity = payload.get("source_identity", "")
    if not isinstance(source_identity, str) or (source_identity and not re.fullmatch("[0-9a-f]{64}", source_identity)):
        raise ValueError("invalid temporal artifact source identity")
    if payload["schema"] == _SCHEMA:
        from dsnnml.training.temporal_candidate_identity import validate_temporal_training_evidence

        validate_temporal_training_evidence(payload.get("training_evidence"),
                                             source_identity=source_identity, sequence_length=sequence)
    elif "training_evidence" in payload or payload["schema"] == JOINT_CANDIDATE_SCHEMA:
        # Evidence-less existing Joint inference files remain inference-only;
        # the strict candidate validator explicitly rejects them.
        from dsnnml.training.joint_candidate_identity import (
            FROZEN_NORMALIZATION,
            validate_joint_training_evidence,
        )

        validate_joint_training_evidence(payload.get("training_evidence"),
            source_identity=source_identity, sequence_length=sequence)
        inherited = payload["training_evidence"]["normalization_policy"] == FROZEN_NORMALIZATION
        if inherited != (payload["schema"] == JOINT_CANDIDATE_SCHEMA):
            raise ValueError("joint final schema must match ordinary or inherited training evidence")
    return TemporalFieldFit(model.eval(), history, best_epoch, payload["basis_identity"], report,
                            variables, points, float(payload["time_step"]), source_identity)
