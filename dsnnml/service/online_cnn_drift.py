"""Internal drift-to-CNN value binding; caller must authenticate parent sources."""

import math

import numpy as np

from dsnnml.domain.candidate_assessment import validate_assessment_artifact
from dsnnml.domain.cnn_geometry import spatial_shape
from dsnnml.domain.cnn_sample_provenance import sample_manifest
from dsnnml.service.candidate_assessment import _digest as file_digest
from dsnnml.service.candidate_assessment import open_assessment_dataset
from dsnnml.service.online_cnn_mapping import _float32
from dsnnml.service.online_drift import _digest, _load, _source, assess_drift_artifacts
from dsnnml.service.online_drift_worker import verify_report as verify_drift_report
from dsnnml.service.online_observation import DATA_LIMIT, _read, _ref
from dsnnml.service.pod_projection_execution import _numeric_npz
from dsnnml.training.online.drift import MAX_ELEMENTS


def bind_cnn_drift(drift, inputs, reference_data, parameters, feature_mapping, *, workspace=None):
    """Bind explicit channel/spatial points, not pooled features or hidden units.

    Reference IDs must identify train rows in the supplied fixed dataset. Caller
    must bind that dataset and parameters to the authenticated parent order;
    this function alone cannot attest parent ownership or authorize an update.
    """
    report = assess_drift_artifacts(**drift)
    reference = _source(drift["reference"])
    current = _source(drift["current"])
    shape = spatial_shape(parameters)
    channels = parameters["input_variables"]
    features = reference.metadata["features"]
    if not isinstance(feature_mapping, list) or len(feature_mapping) != len(features):
        raise ValueError("one explicit CNN grid mapping required per drift feature")
    positions, coordinates = [], []
    for feature, mapping in zip(features, feature_mapping):
        if not isinstance(mapping, dict) or set(mapping) != {"feature_name", "channel", "spatial_index"}:
            raise ValueError("CNN drift feature mapping fields mismatch")
        index = mapping["spatial_index"]
        if (mapping["feature_name"] != feature["name"] or mapping["channel"] not in channels
                or not isinstance(index, list) or len(index) != len(shape)
                or any(type(v) is not int or not 0 <= v < size for v, size in zip(index, shape))):
            raise ValueError("CNN drift feature coordinate mismatch")
        coordinate = (channels.index(mapping["channel"]), *index)
        coordinates.append(coordinate)
        positions.append(int(np.ravel_multi_index(coordinate, (len(channels),) + shape)))
    if len(set(coordinates)) != len(coordinates):
        raise ValueError("duplicate CNN drift feature coordinates")
    ref = _ref(inputs, "dataset", "npz")
    meta = current.metadata
    if ref.metadata != {"contract_id": "online-cnn-input-window-v1", "namespace": meta["sample_namespace"],
            "window_id": meta["window_id"], "sample_ids": meta["sample_ids"], "input_variables": channels}:
        raise ValueError("CNN drift current input identity mismatch")
    data_ref = validate_assessment_artifact(reference_data, parameters)
    manifest = sample_manifest(reference_data)
    if manifest is None or manifest["namespace"] != reference.metadata["sample_namespace"]:
        raise ValueError("CNN drift reference requires matching training sample manifest")
    ids = manifest["splits"]["train"]["sample_ids"]
    lookup = {value: i for i, value in enumerate(ids)}
    if any(value not in lookup for value in reference.metadata["sample_ids"]):
        raise ValueError("CNN drift reference IDs must identify train rows, not held-out rows")
    width = len(channels) * math.prod(shape)
    count = len(meta["sample_ids"])
    left, right = _load(reference), _load(current)
    if count * width + width + sum(a.size for data in (left, right) for a in data.values()) > MAX_ELEMENTS:
        raise ValueError("CNN drift binding exceeds window element budget")
    arrays = _numeric_npz(_read(ref, DATA_LIMIT), {"grids": len(shape) + 2}, byte_limit=DATA_LIMIT,
        element_limit=MAX_ELEMENTS, axis_limit=10000, preserve_dtype=True)
    grids = _float32(arrays["grids"])
    if grids.shape != (count, len(channels)) + shape:
        raise ValueError("CNN drift current grid shape mismatch")
    if not np.array_equal(right["inputs"], grids.reshape(count, width)[:, positions].astype(np.float64)):
        raise ValueError("CNN drift current values differ from actual float32 input points")
    with open_assessment_dataset(reference_data, parameters, workspace=workspace) as (_, dataset):
        for i, sample_id in enumerate(reference.metadata["sample_ids"]):
            row = _float32(dataset.train_grids[lookup[sample_id]]).reshape(width)
            if not np.array_equal(left["inputs"][i], row[positions].astype(np.float64)):
                raise ValueError("CNN drift reference values differ from train input points")
    for source in (reference, current, ref):
        _read(source, DATA_LIMIT)
    result = {"contract": "online-cnn-drift-value-binding-v1", "drift_report": report,
        "reference_split": "train", "feature_mapping": feature_mapping,
        "comparison": "exact_drift_values_to_float32_grid_points",
        "reference_data_sha256": data_ref.checksum, "current_inputs_sha256": ref.checksum,
        "parameters_sha256": _digest(parameters), "request_sha256": _digest({"drift": drift,
            "inputs": inputs, "reference_data": reference_data, "feature_mapping": feature_mapping}),
        "numeric_input_binding_verified": True, "parent_ownership_verified": False,
        "physical_units_verified": False, "execution_authorized": False}
    result["binding_identity_sha256"] = _digest(result)
    return result


def verify_binding_report(body, report):
    """Validate child identity/scope and rehash sources; do not redo grid math."""
    if not isinstance(report, dict):
        raise ValueError("CNN drift report must be an object")
    nested = verify_drift_report(body["drift"], report.get("drift_report"))
    expected = {"contract": "online-cnn-drift-value-binding-v1", "drift_report": nested,
        "reference_split": "train", "feature_mapping": body["feature_mapping"],
        "comparison": "exact_drift_values_to_float32_grid_points",
        "reference_data_sha256": body["reference_data"]["checksum"],
        "current_inputs_sha256": body["inputs"]["checksum"],
        "parameters_sha256": _digest(body["parameters"]),
        "request_sha256": _digest({key: body[key] for key in ("drift", "inputs", "reference_data", "feature_mapping")}),
        "numeric_input_binding_verified": True, "parent_ownership_verified": False,
        "physical_units_verified": False, "execution_authorized": False}
    expected["binding_identity_sha256"] = _digest(expected)
    if _digest(report) != _digest(expected):
        raise ValueError("CNN drift report identity or scope mismatch")
    _read(_ref(body["inputs"], "dataset", "npz"), DATA_LIMIT)
    ref = validate_assessment_artifact(body["reference_data"], body["parameters"])
    path = ref.local_path(verify_checksum=False)
    if path is None or file_digest(path, lambda point: None) != ref.checksum[7:].lower():
        raise ValueError("CNN drift reference data changed after calculation")
    return report
