"""Read-only fixed reference/current input windows, with declared chronology."""

import hashlib
import json

import numpy as np

from dsnnml.service.online_drift_contracts import REPORT_CONTRACT, WINDOW_CONTRACT, reader_spec
from dsnnml.service.online_observation import _coordinates, _identity, _ref, _text, _window
from dsnnml.service.online_observation_contracts import DATA_LIMIT
from dsnnml.service.pod_projection_execution import _numeric_npz, _read
from dsnnml.training.online.drift import MAX_ELEMENTS, assess_input_drift


def _source(raw):
    ref = _ref(raw, "dataset", "npz")
    meta = ref.metadata
    keys = {"contract_id", "window_id", "sample_ids", "sample_namespace", "features",
            "coordinate_frame", "time_origin", "time_unit"}
    if set(meta) != keys or meta["contract_id"] != WINDOW_CONTRACT:
        raise ValueError("drift window metadata contract mismatch")
    _window(meta)
    _coordinates(meta["features"])
    _text(meta["sample_namespace"])
    return ref


def _load(ref):
    data = _numeric_npz(_read(ref, DATA_LIMIT), **reader_spec())
    meta = ref.metadata
    n, k = len(meta["sample_ids"]), len(meta["features"])
    times = data["times_seconds"]
    if data["inputs"].shape != (n, k) or times.shape != (n,):
        raise ValueError("drift arrays must match declared rows and physical columns")
    if times.dtype.kind in "iu" and (np.any(times > 2**53) or np.any(times < -(2**53))):
        raise ValueError("drift time integer exceeds exact float64 range")
    if times[0] < 0 or not np.all(times[1:] > times[:-1]):
        raise ValueError("drift times must strictly increase from nonnegative offsets")
    return data


def _digest(report):
    return hashlib.sha256(json.dumps(report, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def assess_drift_artifacts(reference, current, *, thresholds, minimum_samples):
    """Compare fixed windows, not a model-specific training admission decision.

    Both windows use exactly the same explicit UTC origin and seconds offsets.
    Current must begin after reference ends; declared IDs must not overlap.
    This checks declarations, not physical sampling truth or independence.
    """
    refs = {"reference": _source(reference), "current": _source(current)}
    a, b = refs["reference"].metadata, refs["current"].metadata
    for key in ("features", "coordinate_frame", "time_origin", "time_unit", "sample_namespace"):
        if a[key] != b[key]:
            raise ValueError("drift windows must share physical axes, time origin and sample namespace")
    if a["window_id"] == b["window_id"] or set(a["sample_ids"]) & set(b["sample_ids"]):
        raise ValueError("drift windows require distinct window and sample identities")
    left, right = _load(refs["reference"]), _load(refs["current"])
    if sum(v.size for data in (left, right) for v in data.values()) + len(a["features"]) > MAX_ELEMENTS:
        raise ValueError("combined drift windows exceed element budget")
    if float(right["times_seconds"][0]) <= float(left["times_seconds"][-1]):
        raise ValueError("current window must follow reference without temporal overlap")
    report = assess_input_drift(left["inputs"], right["inputs"],
        feature_names=[f["name"] for f in a["features"]], feature_units=[f["unit"] for f in a["features"]],
        thresholds=thresholds, minimum_samples=minimum_samples)
    for ref in refs.values():
        _read(ref, DATA_LIMIT)
    report.update(contract=REPORT_CONTRACT, source_binding_verified=True,
        binding_scope="local_bytes_and_declared_metadata_only",
        sources={role: {**_identity(ref), "metadata": ref.metadata} for role, ref in refs.items()},
        sample_provenance_verified=False, physical_semantics_verified=False,
        model_binding_verified=False,
        description_zh="固定输入窗口的逐特征分布差异；声明时间先后和样本不重叠不证明真实来源或独立性，不授权训练或发布。")
    report["assessment_identity_sha256"] = _digest(report)
    return report
