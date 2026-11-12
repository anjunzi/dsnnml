"""Pinned supplied-prediction evidence; no inference, training or HTTP route.

Caller authorizes local references. Byte and declaration consistency is checked,
not the truth of provider declarations or provenance of supplied predictions.
"""

import hashlib
import json
from datetime import datetime, timedelta

import numpy as np

from dsnnml.service.online_observation_contracts import (
    DATA_LIMIT,
    METADATA_LIMIT,
    MODEL_LIMIT,
    reader_spec,
)
from dsnnml.service.pod_projection_execution import _numeric_npz, _read, _reference
from dsnnml.training.online.assessment import MAX_ELEMENTS, assess_online_window


def _text(value):
    if not isinstance(value, str) or not value or value != value.strip() or len(value) > 128:
        raise ValueError("online source identity strings must be nonempty and at most 128 characters")


def _identity(ref):
    return {"artifact_id": ref.artifact_id, "version": ref.version, "checksum": ref.checksum}


def _ref(raw, kind, format_name):
    if isinstance(raw, dict) and any(key not in raw for key in ("artifact_id", "version", "checksum", "metadata")):
        raise ValueError("online references require explicit identity, version, checksum and metadata")
    ref = _reference(raw, kind, format_name)
    _text(ref.artifact_id)
    _text(ref.version)
    try:
        metadata = json.dumps(ref.metadata, ensure_ascii=False, sort_keys=True, allow_nan=False).encode("utf-8")
    except (TypeError, ValueError) as exc:
        raise ValueError("online metadata must be finite JSON") from exc
    if len(metadata) > METADATA_LIMIT:
        raise ValueError("online metadata exceeds size limit")
    return ref


def _coordinates(values):
    if not isinstance(values, list) or not 1 <= len(values) <= 512:
        raise ValueError("online outputs require 1..512 physical coordinates")
    for value in values:
        if not isinstance(value, dict) or set(value) != {"name", "unit"}:
            raise ValueError("online output must specify name and unit")
        _text(value["name"])
        _text(value["unit"])
    if len({v["name"] for v in values}) != len(values):
        raise ValueError("online output names must be unique")


def _window(meta):
    _text(meta["window_id"])
    _text(meta["coordinate_frame"])
    ids = meta["sample_ids"]
    if not isinstance(ids, list) or not 1 <= len(ids) <= 10000:
        raise ValueError("online sample_ids require 1..10000 ordered identifiers")
    for value in ids:
        _text(value)
    if len(set(ids)) != len(ids):
        raise ValueError("online sample_ids must be unique")
    if meta["time_unit"] != "s":
        raise ValueError("online observation time unit must be seconds")
    _text(meta["time_origin"])
    try:
        origin = datetime.fromisoformat(meta["time_origin"].replace("Z", "+00:00"))
    except ValueError as exc:
        raise ValueError("online time_origin must be an ISO UTC timestamp") from exc
    if origin.utcoffset() != timedelta(0):
        raise ValueError("online time_origin must explicitly use UTC")


def _arrays(ref, contract):
    return _numeric_npz(_read(ref, DATA_LIMIT), **reader_spec(contract))


def assess_observation_artifacts(model, observations, labels=None, *, runtime_hours, config=None):
    """Assess supplied predictions from matching pinned observation/label windows.

    Model bytes are hashed only, NOT loaded or executed. Service-produced
    inference/Run evidence and training-sample novelty need a later admission
    layer. Always returns execution_authorized=False.
    """
    model_ref = _ref(model, "model", "onnx")
    obs_ref = _ref(observations, "dataset", "npz")
    model_meta, meta = model_ref.metadata, obs_ref.metadata
    if set(model_meta) != {"contract_id", "coordinate_frame", "outputs"} or model_meta["contract_id"] != "online-model-reference-v1":
        raise ValueError("online model reference metadata contract mismatch")
    _coordinates(model_meta["outputs"])
    _text(model_meta["coordinate_frame"])
    required = {"contract_id", "model", "window_id", "sample_ids", "outputs", "coordinate_frame",
                "time_origin", "time_unit", "scale_reference"}
    if set(meta) != required or meta["contract_id"] != "online-observation-window-v1":
        raise ValueError("online observation metadata contract mismatch")
    if meta["model"] != _identity(model_ref):
        raise ValueError("online observations must bind the exact model version and checksum")
    if meta["outputs"] != model_meta["outputs"] or meta["coordinate_frame"] != model_meta["coordinate_frame"]:
        raise ValueError("online observation output axes/units/frame must match model declaration")
    _window(meta)
    scale_ref = meta["scale_reference"]
    if not isinstance(scale_ref, dict) or set(scale_ref) != {"reference_id", "version"}:
        raise ValueError("online scales require a declared reference id and version")
    for value in scale_ref.values():
        _text(value)
    _read(model_ref, MODEL_LIMIT)  # Never deserialize arbitrary model bytes here.
    data = _arrays(obs_ref, "online-observation-window-v1")
    count, width = len(meta["sample_ids"]), len(meta["outputs"])
    times = data["times_seconds"]
    if data["predictions"].shape != (count, width) or data["error_scales"].shape != (width,):
        raise ValueError("online observation rows/columns must match sample ids and outputs")
    if times.shape != (count,) or times[0] < 0 or not np.all(times[1:] > times[:-1]):
        raise ValueError("online sample times must match rows and strictly increase from nonnegative offsets")
    label_ref, targets = None, None
    total = sum(a.size for a in data.values())
    if labels is not None:
        label_ref = _ref(labels, "dataset", "npz")
        expected = {key: meta[key] for key in ("window_id", "sample_ids", "outputs", "coordinate_frame", "time_origin", "time_unit")}
        label_meta = label_ref.metadata
        if set(label_meta) != set(expected) | {"contract_id", "label_source"} or label_meta["contract_id"] != "online-label-window-v1":
            raise ValueError("online label metadata contract mismatch")
        if any(label_meta[key] != value for key, value in expected.items()):
            raise ValueError("online labels must match exact ordered sample ids, window, axes and times")
        _text(label_meta["label_source"])
        label_data = _arrays(label_ref, "online-label-window-v1")
        if label_data["targets"].shape != (count, width) or not np.array_equal(label_data["times_seconds"], times):
            raise ValueError("online label arrays must align exactly, without interpolation")
        total += sum(a.size for a in label_data.values())
        targets = label_data["targets"]
    if total > MAX_ELEMENTS:
        raise ValueError("online observation and labels exceed combined element budget")
    report = assess_online_window(data["predictions"], targets,
        output_names=[o["name"] for o in meta["outputs"]], output_units=[o["unit"] for o in meta["outputs"]],
        error_scales=data["error_scales"], runtime_hours=runtime_hours, config=config)
    refs = [(model_ref, MODEL_LIMIT), (obs_ref, DATA_LIMIT)]
    if label_ref is not None:
        refs.append((label_ref, DATA_LIMIT))
    for ref, limit in refs:
        _read(ref, limit)  # Reject concurrent source replacement before returning evidence.
    report.update(contract="online-supplied-observation-assessment-v1",
        sources={role: {**_identity(ref), "metadata": ref.metadata}
                 for role, (ref, _) in zip(("model", "observations", "labels"), refs)},
        source_binding_verified=True, binding_scope="local_bytes_and_declared_metadata_only",
        prediction_model_execution_verified=False, label_truth_verified=False,
        model_format_verified=False,
        runtime_hours_verified=False,
        sample_novelty_verified=False, scale_reference_verified=False,
        description_zh="仅核验绑定字节与声明一致，不证明预测由该模型产生、标签真实性、样本全新或尺度合理性；不能授权训练或发布。")
    encoded = json.dumps(report, sort_keys=True, ensure_ascii=False, allow_nan=False, separators=(",", ":")).encode("utf-8")
    report["assessment_identity_sha256"] = hashlib.sha256(encoded).hexdigest()
    return report
