"""Read-only local evaluation, tiny analytic reference, no optimization."""

import copy
import hashlib
import io
import json
import zipfile

import numpy as np
import pytest
import torch

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.pod_projection_execution import evaluate_pod_projection
from tests.models.test_pod_projection_artifact import metadata, package


def inputs(directory, *, compressed=False, payload=None):
    model_path = directory / "projection.zip"
    raw = package()
    model_path.write_bytes(raw)
    source, _ = metadata()
    model = ArtifactRef.from_local_file("projection", model_path, kind="model", format="zip",
                                        metadata={"contract_id": "pod-source-projection-v1"}).to_dict()
    data_path = directory / "trajectory.npz"
    times = np.arange(4) * .25
    states = np.column_stack((5 * np.exp(-times), 2 * np.exp(-2 * times)))
    arrays = {"initial_state": np.array([5., 2.]), "controls": np.zeros((3, 1)),
              "times_seconds": times, "reference_states": states, "reference_outputs": 2 * states[:-1, :1]}
    if payload is None:
        (np.savez_compressed if compressed else np.savez)(data_path, **arrays)
    else:
        data_path.write_bytes(payload)
    declaration = {"contract_id": "pod-projection-trajectory-v1", "projection_sha256": hashlib.sha256(raw).hexdigest(),
                   "coordinate_frame": source["coordinate_frame"], "time_unit": "s", "control_hold": "zero_order",
                   "output_alignment": "interval_start", **{key: source[key] for key in ("states", "controls", "outputs")}}
    data = ArtifactRef.from_local_file("trajectory", data_path, kind="dataset", format="npz", metadata=declaration).to_dict()
    return model, data


def test_bound_evaluation_reports_physical_axes_and_preserves_inputs(tmp_path):
    model, data = inputs(tmp_path)
    original = copy.deepcopy((model, data))
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    rng = torch.get_rng_state().clone()
    result = evaluate_pod_projection(model, data)
    assert result["metrics"]["state_error"]["rmse_per_coordinate"][1] > 1
    assert result["metrics"]["output_error"]["max_abs_per_coordinate"][0] < 1e-12
    assert result["coordinates"]["states"][0]["unit"] == "K"
    assert result["projection"]["checksum"] == model["checksum"]
    assert result["trajectory"]["version"] == data["version"]
    json.dumps(result, allow_nan=False)
    assert (model, data) == original
    assert torch.equal(rng, torch.get_rng_state())
    assert before == {path.name: path.read_bytes() for path in tmp_path.iterdir()}


@pytest.mark.parametrize("fault", ["version", "digest", "unit", "order", "time", "projection", "remote"])
def test_bad_binding_rejected(tmp_path, fault):
    model, data = inputs(tmp_path)
    if fault == "version":
        data["version"] = ""
    elif fault == "digest":
        data["checksum"] = "sha256:" + "0" * 64
    elif fault == "unit":
        data["metadata"]["states"][0]["unit"] = "C"
    elif fault == "order":
        data["metadata"]["states"].reverse()
    elif fault == "time":
        data["metadata"]["output_alignment"] = "interval_end"
    elif fault == "projection":
        data["metadata"]["projection_sha256"] = "0" * 64
    else:
        model["uri"] = "https://example.invalid/projection.zip"
    with pytest.raises(ValueError):
        evaluate_pod_projection(model, data)


def test_compressed_npz_rejected(tmp_path):
    with pytest.raises(ValueError, match="未压缩"):
        evaluate_pod_projection(*inputs(tmp_path, compressed=True))


@pytest.mark.parametrize("fault", ["object", "shape", "trailing", "nan"])
def test_bad_npy_rejected_before_loading(tmp_path, fault):
    model, data = inputs(tmp_path)
    path = tmp_path / "trajectory.npz"
    with zipfile.ZipFile(path) as archive:
        entries = {name: archive.read(name) for name in archive.namelist()}
    stream = io.BytesIO()
    if fault == "shape":
        np.lib.format.write_array_header_1_0(stream, {"descr": "<f8", "fortran_order": False, "shape": (10**9,)})
    elif fault == "trailing":
        stream.write(entries["initial_state.npy"] + b"extra")
    else:
        np.save(stream, np.array([object(), object()], dtype=object) if fault == "object" else np.array([np.nan, 2.]))
    entries["initial_state.npy"] = stream.getvalue()
    with zipfile.ZipFile(path, "w") as archive:
        for name, value in entries.items():
            archive.writestr(name, value)
    data["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        evaluate_pod_projection(model, data)
