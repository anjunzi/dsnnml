"""Reproduce CNN predictions and compare mapped float32 input/label rows on CPU."""

import hashlib
import json

import numpy as np

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_geometry import spatial_shape
from dsnnml.service.candidate_assessment import _digest as file_digest
from dsnnml.service.candidate_assessment import open_assessment_dataset
from dsnnml.service.online_observation import DATA_LIMIT, MODEL_LIMIT, _arrays, _read, _ref
from dsnnml.service.pod_projection_execution import _numeric_npz
from dsnnml.training.online.assessment import MAX_ELEMENTS

RTOL, ATOL = 1e-5, 1e-6


def _digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False, separators=(",", ":")).encode("utf-8")).hexdigest()


def _sources(body):
    observation = body["observation"]
    return {"inputs": body["inputs"], "model": observation["model"],
        "observations": observation["observations"], "labels": observation["labels"],
        "candidate_data": body["candidate"]["artifact"],
        "adaptation_data": body["candidate"]["assessment"]["adaptation_data"]}


def _expected_report(body):
    return {"contract": "online-cnn-numeric-mapping-v1", "request_sha256": _digest(body),
        "matched_rows": len(body["mapping"]), "float32_inputs_labels_equal": True,
        "parent_prediction_reproduced": True, "prediction_rtol": RTOL, "prediction_atol": ATOL,
        "historical_prediction_origin_verified": False, "physical_units_verified": False,
        "label_truth_verified": False, "execution_authorized": False,
        "source_sha256": {role: ref["checksum"] for role, ref in _sources(body).items()}}


def verify_mapping_report(body, report):
    expected = _expected_report(body)
    if _digest(report) != _digest(expected):
        raise ValueError("numeric mapping report identity or evidence flags differ")
    for role, raw in _sources(body).items():
        if role in {"candidate_data", "adaptation_data"}:
            ref = ArtifactRef.from_value(raw)
            path = ref.local_path(verify_checksum=False)
            if path is None or file_digest(path, lambda point: None) != ref.checksum[7:].lower():
                raise ValueError("mapped dataset source changed")
        else:
            ref = _ref(raw, "model" if role == "model" else "dataset", "onnx" if role == "model" else "npz")
            _read(ref, MODEL_LIMIT if role == "model" else DATA_LIMIT)
    return report


def _float32(values):
    with np.errstate(over="ignore", invalid="ignore"):
        converted = np.asarray(values, dtype=np.float32)
    if not np.isfinite(converted).all():
        raise ValueError("mapped values must remain finite float32")
    return converted


def verify_numeric_mapping(body, *, workspace=None):
    import onnxruntime as ort

    parameters, mapping = body["parameters"], body["mapping"]
    observation = body["observation"]
    meta = observation["observations"]["metadata"]
    ref = _ref(body["inputs"], "dataset", "npz")
    expected_meta = {"contract_id": "online-cnn-input-window-v1", "namespace": body["namespace"],
        "window_id": meta["window_id"], "sample_ids": meta["sample_ids"],
        "input_variables": parameters["input_variables"]}
    if ref.metadata != expected_meta or [row["sample_id"] for row in mapping] != meta["sample_ids"]:
        raise ValueError("CNN input window identity or ordering mismatch")
    if [value["name"] for value in meta["outputs"]] != parameters["output_variables"]:
        raise ValueError("CNN observation output order mismatch")
    shape = spatial_shape(parameters)
    values = _numeric_npz(_read(ref, DATA_LIMIT), {"grids": len(shape) + 2}, byte_limit=DATA_LIMIT,
        element_limit=MAX_ELEMENTS, axis_limit=10000)
    grids = _float32(values["grids"])
    if grids.shape != (len(mapping), len(parameters["input_variables"])) + shape:
        raise ValueError("CNN input window grid shape mismatch")
    obs = _arrays(_ref(observation["observations"], "dataset", "npz"), "online-observation-window-v1")
    labels = _arrays(_ref(observation["labels"], "dataset", "npz"), "online-label-window-v1")
    if grids.size + sum(value.size for value in list(obs.values()) + list(labels.values())) > MAX_ELEMENTS:
        raise ValueError("combined numeric window budget exceeded")
    targets = _float32(labels["targets"])
    width = len(parameters["output_variables"])
    if targets.shape != (len(mapping), width) or obs["predictions"].shape != targets.shape:
        raise ValueError("CNN prediction/label shape mismatch")
    for role, split in (("candidate_data", "train"), ("adaptation_data", "test")):
        raw = _sources(body)[role]
        with open_assessment_dataset(raw, parameters, workspace=workspace) as (_, data):
            source_grids, source_targets = getattr(data, split + "_grids"), getattr(data, split + "_targets")
            ids = raw["metadata"]["sample_provenance"]["splits"][split]["sample_ids"]
            for index, row in enumerate(mapping):
                if row["role"] != role:
                    continue
                position = row["row"]
                if (row["split"] != split or type(position) is not int or not 0 <= position < len(ids)
                        or ids[position] != row["sample_id"]):
                    raise ValueError("CNN mapping row identity mismatch")
                if (not np.array_equal(grids[index], _float32(source_grids[position]))
                        or not np.array_equal(targets[index], _float32(source_targets[position]))):
                    raise ValueError("mapped CNN inputs or labels differ from dataset rows")
    if any(row["role"] not in {"candidate_data", "adaptation_data"} for row in mapping):
        raise ValueError("unsupported mapped dataset role")
    model = _ref(observation["model"], "model", "onnx")
    options = ort.SessionOptions()
    options.intra_op_num_threads = options.inter_op_num_threads = 1
    session = ort.InferenceSession(_read(model, MODEL_LIMIT), sess_options=options, providers=["CPUExecutionProvider"])
    flat = grids.reshape(len(grids), -1)
    inputs, outputs = session.get_inputs(), session.get_outputs()
    if (len(inputs) != 1 or len(outputs) != 1 or inputs[0].type != "tensor(float)"
            or len(inputs[0].shape) != 2 or inputs[0].shape[1] != flat.shape[1]):
        raise ValueError("CNN model input contract mismatch")
    batch_size = max(1, min(64, 262144 // flat.shape[1]))
    for start in range(0, len(flat), batch_size):
        predicted = session.run(None, {inputs[0].name: flat[start:start + batch_size]})[0]
        expected = obs["predictions"][start:start + batch_size]
        if predicted.shape != expected.shape or not np.isfinite(predicted).all() or not np.allclose(predicted, expected, rtol=RTOL, atol=ATOL):
            raise ValueError("supplied predictions cannot be reproduced by the bound parent")
    return verify_mapping_report(body, _expected_report(body))
