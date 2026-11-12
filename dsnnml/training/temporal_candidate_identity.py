"""Internal observed-window identities; no candidate admission or model fitting.

The owner must separately pin file bytes and validate the frozen parent recipe.
Training identity excludes timestamps: they are not network inputs. Sampling
interval compatibility is a separate, mandatory parent check.
"""

import hashlib
import json
import re

import numpy as np

from dsnnml.training.temporal_field_data import MAX_TEMPORAL_BYTES, TemporalFieldDataset, _names
from dsnnml.training.temporal_windows import TemporalWindowPlan

MAX_CANDIDATE_WINDOWS = 100_000
_KIND = "same-grid-observed-windows-v1"


def temporal_training_evidence(data, *, check=lambda: None, max_windows=None):
    """Describe actual observed-window training data, never historical guesses."""
    from dsnnml.training.temporal_field_training import temporal_source_identity

    fingerprint = temporal_candidate_fingerprint(data, check=check, max_windows=max_windows)
    return {"schema": "same-grid-observed-training-v1", "dataset_fingerprint": fingerprint,
            "source_identity": temporal_source_identity(data),
            "window_plans": {name: {"start": plan.start, "stop": plan.stop,
                                   "sequence_length": plan.sequence_length, "stride": plan.stride}
                             for name, plan in data.plans.items()},
            "normalization_policy": "training_rows_pod_coefficients_population_std",
            "evaluation_mode": "observed_history_one_step"}


def temporal_inherited_evidence(parent, parent_evidence, data, *, check=lambda: None):
    """Keep immediate-parent and root projection/scaling provenance separate."""
    from dsnnml.training.temporal_candidate_resume import parent_identity

    validate_temporal_training_evidence(parent_evidence, source_identity=parent.source_identity,
                                         sequence_length=parent.model.sequence_length)
    evidence = temporal_training_evidence(data, check=check)
    origin = parent_evidence.get("frozen_parent")
    evidence["normalization_policy"] = "frozen_parent_pod_coefficient_normalization"
    evidence["frozen_parent"] = {
        "parent_identity": parent_identity(parent, parent_evidence),
        "pod_source_identity": origin["pod_source_identity"] if origin else parent.source_identity,
        "normalization_source_identity": origin["normalization_source_identity"] if origin else parent.source_identity,
        "pod_fit_samples": origin["pod_fit_samples"] if origin else parent.pod_report["n_snapshots"],
    }
    return evidence


def validate_temporal_training_evidence(evidence, *, source_identity, sequence_length,
                                        max_windows=None):
    """Validate evidence structure/binding; a pinned producer establishes origin."""
    max_windows = _resolve_window_budget(max_windows)
    keys = {"schema", "dataset_fingerprint", "source_identity", "window_plans",
            "normalization_policy", "evaluation_mode"}
    inherited = isinstance(evidence, dict) and evidence.get("normalization_policy") == "frozen_parent_pod_coefficient_normalization"
    if inherited:
        keys.add("frozen_parent")
    if (not isinstance(evidence, dict) or set(evidence) != keys
            or evidence["schema"] != "same-grid-observed-training-v1"
            or evidence["source_identity"] != source_identity
            or not isinstance(source_identity, str) or not re.fullmatch("[0-9a-f]{64}", source_identity)
            or (not inherited and evidence["normalization_policy"] != "training_rows_pod_coefficients_population_std")
            or evidence["evaluation_mode"] != "observed_history_one_step"):
        raise ValueError("invalid temporal training evidence")
    if inherited:
        origin = evidence["frozen_parent"]
        if (not isinstance(origin, dict) or set(origin) != {"parent_identity", "pod_source_identity",
                                                           "normalization_source_identity", "pod_fit_samples"}
                or type(origin["pod_fit_samples"]) is not int or origin["pod_fit_samples"] < 2
                or any(not isinstance(origin[key], str) or not re.fullmatch("[0-9a-f]{64}", origin[key])
                       for key in ("parent_identity", "pod_source_identity", "normalization_source_identity"))):
            raise ValueError("invalid temporal frozen-parent evidence")
    fingerprint = evidence["dataset_fingerprint"]
    if (not isinstance(fingerprint, dict)
            or set(fingerprint) != {"kind", "sha256", "training_sha256", "split_sha256"}
            or fingerprint["kind"] != _KIND
            or any(not isinstance(fingerprint[key], str) or not re.fullmatch("[0-9a-f]{64}", fingerprint[key])
                   for key in ("sha256", "training_sha256", "split_sha256"))):
        raise ValueError("invalid temporal training fingerprint")
    plans = evidence["window_plans"]
    if not isinstance(plans, dict) or set(plans) != {"train", "validation", "test"}:
        raise ValueError("invalid temporal evidence partitions")
    previous, stride, rows = 0, None, []
    for name in ("train", "validation", "test"):
        row = plans[name]
        if not isinstance(row, dict) or set(row) != {"start", "stop", "sequence_length", "stride"}:
            raise ValueError("invalid temporal evidence window plan")
        plan = TemporalWindowPlan(**row)
        if (plan.start != previous or plan.sequence_length != sequence_length
                or len(plan) > max_windows or (stride is not None and plan.stride != stride)):
            raise ValueError("temporal evidence window rules disagree")
        previous, stride = plan.stop, plan.stride
        rows.append([name, plan.start, plan.stop, plan.sequence_length, plan.stride])
    header = json.dumps([_KIND, "partitions", rows], sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
    if hashlib.sha256(header + b"\0").hexdigest() != fingerprint["split_sha256"]:
        raise ValueError("temporal evidence split digest mismatch")


def _resolve_window_budget(value):
    if value is None:
        return MAX_CANDIDATE_WINDOWS
    # A canonical row needs at least float64 time plus one float32 field.
    if type(value) is not int or not 1 <= value <= MAX_TEMPORAL_BYTES // 12:
        raise ValueError("invalid temporal identity window budget")
    return value


def temporal_candidate_fingerprint(data, *, check=lambda: None, max_windows=None):
    """Hash full canonical data, actual used training fields, and split semantics.

    Hash the union of used observations plus the ordered window plan rather than
    expanding overlapping windows. Unused gaps/tails cannot make training 'new'.
    Work is bounded by source bytes/window count, not a training/RSS guarantee.
    Input arrays, RNG, files and models are never modified.
    """
    max_windows = _resolve_window_budget(max_windows)
    if not isinstance(data, TemporalFieldDataset):
        raise ValueError("temporal candidate identity requires validated field data")
    variables, points = _names(data.field_variables, "field_variables"), _names(data.point_ids, "point_ids")
    times, fields = data.times, data.snapshots
    if (not isinstance(times, np.ndarray) or times.dtype != np.float64 or times.ndim != 1 or len(times) < 6
            or not isinstance(fields, np.ndarray) or fields.dtype != np.float32
            or fields.shape != (len(times), len(points), len(variables))
            or times.nbytes + fields.nbytes > MAX_TEMPORAL_BYTES):
        raise ValueError("temporal candidate canonical arrays exceed shape/type/byte contract")
    check()
    steps = np.diff(times)
    if (not np.isfinite(times).all() or not np.isfinite(steps).all() or not (steps > 0).all()
            or not np.allclose(steps, steps[0], rtol=1e-6, atol=0)):
        raise ValueError("temporal candidate identity requires regular finite time")
    plans = data.plans
    if not isinstance(plans, dict) or set(plans) != {"train", "validation", "test"}:
        raise ValueError("temporal candidate requires three exact partitions")
    previous, plan_rows = 0, []
    for name in ("train", "validation", "test"):
        plan = plans[name]
        if type(plan) is not TemporalWindowPlan:
            raise ValueError("temporal candidate requires validated window plans")
        # Frozen dataclass instances normally enforce these invariants; recheck
        # them before any range/count is derived from an internal caller's data.
        plan.__post_init__()
        if plan.start != previous or plan.stop > len(times):
            raise ValueError("temporal candidate partitions must be disjoint and complete")
        if len(plan) > max_windows:
            raise ValueError("temporal candidate window budget exceeded")
        plan_rows.append([name, plan.start, plan.stop, plan.sequence_length, plan.stride])
        previous = plan.stop
    if previous != len(times) or len({(p.sequence_length, p.stride) for p in plans.values()}) != 1:
        raise ValueError("temporal candidate partitions/window rules disagree")
    axes = {"field_variables": list(variables), "point_ids": list(points)}

    def begin(scope, metadata):
        header = json.dumps([_KIND, scope, metadata], sort_keys=True, separators=(",", ":"), allow_nan=False).encode("utf-8")
        return hashlib.sha256(header + b"\0")

    def append(digest, values, start, stop, dtype):
        width = int(np.prod(values.shape[1:])) if values.ndim > 1 else 1
        rows = max(1, 262144 // width)
        for offset in range(start, stop, rows):
            check()
            block = values[offset:min(offset + rows, stop)]
            if not np.isfinite(block).all():
                raise ValueError("temporal candidate identity requires finite observations")
            digest.update(block.astype(dtype, copy=False).tobytes(order="C"))

    full = begin("full", {**axes, "times_shape": list(times.shape), "fields_shape": list(fields.shape)})
    append(full, times, 0, len(times), "<f8")
    append(full, fields, 0, len(fields), "<f4")
    train = plans["train"]
    training = begin("training", {**axes, "window_count": len(train), "sequence_length": train.sequence_length,
                                  "stride": train.stride})
    width = train.sequence_length + 1  # History plus its next-row target.
    if train.stride <= width:
        append(training, fields, train.start, train.start + (len(train) - 1) * train.stride + width, "<f4")
    else:
        for index in range(len(train)):
            start = train.start + index * train.stride
            append(training, fields, start, start + width, "<f4")
    check()
    return {"kind": _KIND, "sha256": full.hexdigest(), "training_sha256": training.hexdigest(),
            "split_sha256": begin("partitions", plan_rows).hexdigest()}
