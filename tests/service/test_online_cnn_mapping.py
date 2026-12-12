"""Tiny actual CPU ONNX reproduction, mapped rows and fail-closed evidence."""
import copy
import hashlib

import numpy as np
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.export.torchscript import torchscript_export
from dsnnml.service.online_cnn_mapping import verify_mapping_report, verify_numeric_mapping
from tests.service.test_candidate_assessment import artifact, model
from tests.service.test_cnn_sample_provenance import manifest
from tests.service.test_online_observation import sources


def mapping_body(root):
    model_ref, observations, labels = sources(root)
    raw = model(root / "model.onnx", 1)
    model_ref["checksum"] = "sha256:" + hashlib.sha256(raw).hexdigest()
    observations["metadata"]["model"]["checksum"] = model_ref["checksum"]
    np.savez(root / "observations.npz", predictions=np.ones((2, 1)), times_seconds=np.array([0., 1.]), error_scales=np.ones(1))
    observations["checksum"] = "sha256:" + hashlib.sha256((root / "observations.npz").read_bytes()).hexdigest()
    parameters = {"input_variables": ["input"], "output_variables": ["temperature"], "grid_height": 2, "grid_width": 2}
    training = artifact(root / "training.npz", 0, parameters)
    adaptation = artifact(root / "adaptation.npz", 0, parameters)
    for name, ref in (("candidate", training), ("adaptation", adaptation)):
        ref["metadata"]["sample_provenance"] = manifest(name)
    ids = ["candidatetrain0", "adaptationtest1"]
    for ref in (observations, labels):
        ref["metadata"]["sample_ids"] = ids
    path = root / "inputs.npz"
    np.savez(path, grids=np.ones((2, 1, 2, 2), dtype=np.float32))
    inputs = ArtifactRef.from_local_file("inputs", path, kind="dataset", format="npz", version="v1", metadata={
        "contract_id": "online-cnn-input-window-v1", "namespace": "synthetic-fixture", "window_id": "window-1",
        "sample_ids": ids, "input_variables": ["input"]}).to_dict()
    return {"inputs": inputs, "observation": {"model": model_ref, "observations": observations, "labels": labels},
        "candidate": {"artifact": training, "assessment": {"adaptation_data": adaptation}}, "parameters": parameters,
        "mapping": [{"sample_id": ids[0], "role": "candidate_data", "split": "train", "row": 0},
                    {"sample_id": ids[1], "role": "adaptation_data", "split": "test", "row": 1}],
        "namespace": "synthetic-fixture"}


def test_exact_rows_and_parent_reproduction_do_not_attest_history_or_units(tmp_path):
    request = mapping_body(tmp_path)
    report = verify_numeric_mapping(request, workspace=tmp_path)
    assert report["matched_rows"] == 2 and report["float32_inputs_labels_equal"]
    assert report["parent_prediction_reproduced"] and not report["historical_prediction_origin_verified"]
    assert not report["label_truth_verified"] and not report["physical_units_verified"]
    assert verify_mapping_report(request, report) == report
    for field, bad_value in (("execution_authorized", True), ("label_truth_verified", 0),
                             ("prediction_atol", 1), ("matched_rows", 3), ("request_sha256", "0" * 64)):
        bad = {**report, field: bad_value}
        with pytest.raises(ValueError):
            verify_mapping_report(request, bad)


@pytest.mark.parametrize("fault", ["inputs", "labels", "predictions", "input_order", "output_order", "row",
                                  "split", "role", "stale_checksum", "budget"])
def test_numeric_or_mapping_mismatch_fails(tmp_path, monkeypatch, fault):
    request = mapping_body(tmp_path)
    if fault in {"inputs", "labels", "predictions", "stale_checksum"}:
        path, ref, key = {"inputs": (tmp_path / "inputs.npz", request["inputs"], "grids"),
            "labels": (tmp_path / "labels.npz", request["observation"]["labels"], "targets"),
            "predictions": (tmp_path / "observations.npz", request["observation"]["observations"], "predictions"),
            "stale_checksum": (tmp_path / "inputs.npz", request["inputs"], "grids")}[fault]
        with np.load(path) as data:
            values = {name: data[name] for name in data.files}
        values[key] += 1
        np.savez(path, **values)
        if fault != "stale_checksum":
            ref["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    elif fault == "input_order":
        request["inputs"]["metadata"]["sample_ids"] = list(reversed(request["inputs"]["metadata"]["sample_ids"]))
    elif fault == "output_order":
        request["parameters"]["output_variables"] = ["wrong"]
    elif fault == "row":
        request["mapping"][0]["row"] = 1
    elif fault == "split":
        request["mapping"][0]["split"] = "test"
    elif fault == "role":
        request["mapping"][0]["role"] = "retention_data"
    else:
        monkeypatch.setattr("dsnnml.service.online_cnn_mapping.MAX_ELEMENTS", 10)
    with pytest.raises(ValueError):
        verify_numeric_mapping(request, workspace=tmp_path)


def test_sources_rechecked_after_child_report(tmp_path):
    request = mapping_body(tmp_path)
    report = verify_numeric_mapping(request, workspace=tmp_path)
    (tmp_path / "training.npz").write_bytes(b"changed")
    with pytest.raises(ValueError):
        verify_mapping_report(request, copy.deepcopy(report))


@pytest.mark.parametrize("dimension,shape", [(1, (4,)), (3, (2, 2, 2))])
def test_nd_cpu_numeric_mapping_uses_existing_spatial_axes(tmp_path, dimension, shape):
    import torch

    request = mapping_body(tmp_path)
    parameters = request["parameters"]
    parameters.pop("grid_height")
    parameters.pop("grid_width")
    parameters["component_definition"] = {"architecture": {"spatial_dimension": dimension}}
    parameters.update(dict(zip(("grid_length",) if dimension == 1 else ("grid_depth", "grid_height", "grid_width"), shape)))
    for role, ref in (("inputs", request["inputs"]), ("candidate", request["candidate"]["artifact"]),
                      ("adaptation", request["candidate"]["assessment"]["adaptation_data"])):
        path = ArtifactRef.from_value(ref).local_path(verify_checksum=False)
        if role == "inputs":
            data = {"grids": np.ones((2, 1) + shape, dtype=np.float32)}
        else:
            data = {}
            for split in ("train", "validation", "test"):
                data[split + "_grids"] = np.ones((2, 1) + shape, dtype=np.float32)
                data[split + "_targets"] = np.zeros((2, 1), dtype=np.float32)
        np.savez(path, **data)
        ref["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    width = int(np.prod(shape))
    layer = torch.nn.Linear(width, 1).eval()
    with torch.no_grad():
        layer.weight.zero_()
        layer.bias.fill_(1)
    path = tmp_path / "model.onnx"
    torchscript_export(layer, torch.zeros(1, width), str(path), input_names=["grids"], output_names=["predictions"],
        dynamic_axes={"grids": {0: "batch"}, "predictions": {0: "batch"}})
    checksum = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    request["observation"]["model"]["checksum"] = checksum
    request["observation"]["observations"]["metadata"]["model"]["checksum"] = checksum
    assert verify_numeric_mapping(request, workspace=tmp_path)["parent_prediction_reproduced"]
