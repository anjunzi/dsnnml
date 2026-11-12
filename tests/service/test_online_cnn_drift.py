import copy

import numpy as np
import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.online_cnn_drift import bind_cnn_drift
from tests.service.test_candidate_assessment import artifact
from tests.service.test_cnn_sample_provenance import manifest
from tests.service.test_online_drift import replace, sources


def request(root, dimension=2):
    shape = {1: (4,), 2: (2, 2), 3: (2, 2, 2)}[dimension]
    params = {"input_variables": ["input"], "output_variables": ["output"], "spatial_dimension": dimension}
    params.update(dict(zip({1: ("grid_length",), 2: ("grid_height", "grid_width"),
                          3: ("grid_depth", "grid_height", "grid_width")}[dimension], shape)))
    reference, current = sources(root)
    for ref in (reference, current):
        ref["metadata"]["sample_namespace"] = "synthetic-fixture"
    reference["metadata"]["sample_ids"] = ["parenttrain1", "parenttrain0"]
    old = artifact(root / "old.npz", 0, params)
    old["metadata"]["sample_provenance"] = manifest("parent")
    rows = np.arange(2 * np.prod(shape), dtype=np.float32).reshape((2, 1) + shape)
    arrays = {split + "_" + kind: rows if kind == "grids" else np.zeros((2, 1), dtype=np.float32)
              for split in ("train", "validation", "test") for kind in ("grids", "targets")}
    old = replace(old, **arrays)
    reference = replace(reference, inputs=rows[::-1].reshape(2, -1)[:, :1].astype(np.float64))
    current = replace(current, inputs=rows.reshape(2, -1)[:, :1].astype(np.float64))
    path = root / "grids.npz"
    np.savez(path, grids=rows)
    inputs = ArtifactRef.from_local_file("grids", path, kind="dataset", format="npz", version="v1",
        metadata={"contract_id": "online-cnn-input-window-v1", "namespace": "synthetic-fixture",
            "window_id": current["metadata"]["window_id"], "sample_ids": list(current["metadata"]["sample_ids"]),
            "input_variables": ["input"]}).to_dict()
    return dict(drift=dict(reference=reference, current=current, thresholds=[.5], minimum_samples=2),
        inputs=inputs, reference_data=old, parameters=params,
        feature_mapping=[{"feature_name": "temperature", "channel": "input", "spatial_index": [0] * dimension}])


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_nd_point_values_and_reordered_train_ids(tmp_path, dimension):
    body = request(tmp_path, dimension)
    result = bind_cnn_drift(**body, workspace=tmp_path)
    assert result["numeric_input_binding_verified"]
    assert not result["parent_ownership_verified"] and not result["physical_units_verified"]
    assert result["drift_report"]["metrics"]["maximum_distance"] == 0.
    assert not result["execution_authorized"]


@pytest.mark.parametrize("fault", ["reference_value", "current_value", "heldout", "namespace", "channel", "index", "name", "order"])
def test_mapping_failures(tmp_path, fault):
    body = request(tmp_path)
    if fault in ("reference_value", "current_value"):
        role = fault.split("_")[0]
        body["drift"][role] = replace(body["drift"][role], inputs=np.full((2, 1), 99.))
    elif fault == "heldout":
        body["drift"]["reference"]["metadata"]["sample_ids"][0] = "parenttest0"
    elif fault == "namespace":
        body["reference_data"]["metadata"]["sample_provenance"]["namespace"] = "wrong"
    elif fault == "order":
        body["inputs"]["metadata"]["sample_ids"].reverse()
    else:
        key, value = {"channel": ("channel", "wrong"), "index": ("spatial_index", [True, 0]),
                      "name": ("feature_name", "wrong")}[fault]
        body["feature_mapping"][0][key] = value
    with pytest.raises(ValueError):
        bind_cnn_drift(**copy.deepcopy(body), workspace=tmp_path)
