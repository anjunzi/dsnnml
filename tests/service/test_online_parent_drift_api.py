import copy
import hashlib

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.online_drift_api import ParentCNNDriftRequest
from dsnnml.service.online_parent_observation import _digest
from tests.service.test_cnn_api import _dataset, _request, _wait
from tests.service.test_cnn_sample_provenance import manifest


def windows(root, arrays, parameters):
    refs = {}
    grids = arrays["train_grids"][:2].astype(np.float32)
    spatial_index = [size - 1 for size in grids.shape[2:]]
    point = (slice(None), 1, *spatial_index)
    for role, offset in (("reference", 0), ("current", 2)):
        path = root / (role + "_window.npz")
        np.savez(path, inputs=grids[point].astype(np.float64).reshape(2, 1), times_seconds=np.array([offset, offset + 1]))
        refs[role] = ArtifactRef.from_local_file(role, path, kind="dataset", format="npz", version="v1",
            metadata={"contract_id": "online-input-drift-window-v1", "window_id": role,
                "sample_ids": ["parenttrain0", "parenttrain1"] if role == "reference" else ["new0", "new1"],
                "sample_namespace": "synthetic-fixture", "features": [{"name": "point", "unit": "1"}],
                "coordinate_frame": "synthetic", "time_origin": "2026-10-03T00:00:00Z", "time_unit": "s"}).to_dict()
    path = root / "inputs.npz"
    np.savez(path, grids=grids)
    inputs = ArtifactRef.from_local_file("inputs", path, kind="dataset", format="npz", version="v1",
        metadata={"contract_id": "online-cnn-input-window-v1", "namespace": "synthetic-fixture",
            "window_id": "current", "sample_ids": ["new0", "new1"],
            "input_variables": parameters["input_variables"]}).to_dict()
    return {"drift": dict(refs, thresholds=[.5], minimum_samples=2), "inputs": inputs,
        "feature_mapping": [{"feature_name": "point", "channel": parameters["input_variables"][1], "spatial_index": spatial_index}]}


@pytest.mark.parametrize("dimension", [1, 2, 3])
def test_real_one_epoch_parent_and_restart_read_only_binding(tmp_path, dimension):
    path = tmp_path / "parent.npz"
    if dimension == 2:
        arrays = _dataset(path)
    else:
        from scripts.generate_cnn_nd_samples import arrays as nd_arrays

        arrays = nd_arrays(dimension)
        np.savez_compressed(path, **arrays)
    order = _request(path)
    if dimension != 2:
        from scripts.generate_cnn_nd_samples import parameters

        order["recipe_snapshot"]["nodes"][0]["parameters"] = parameters(dimension)
    params = order["recipe_snapshot"]["nodes"][0]["parameters"]
    params["epochs"] = 1
    parent_ref = order["data_bindings"]["cnn.training_data"]
    parent_ref["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    parent_ref["metadata"].update(input_variables=params["input_variables"], output_variables=params["output_variables"])
    order["data_bindings"]["cnn.training_data"]["metadata"]["sample_provenance"] = manifest(
        "parent", tuple(len(arrays[s + "_grids"]) for s in ("train", "validation", "test")))
    body = windows(tmp_path, arrays, params)
    jobs = tmp_path / "jobs"
    reports = []
    app = create_app(jobs_dir=jobs)
    with TestClient(app) as client:
        result = client.post("/production-orders", json=order)
        assert result.status_code == 202, result.text
        job_id = result.json()["job_id"]
        assert _wait(client, job_id)["status"] == "succeeded"
        model = client.get(f"/jobs/{job_id}/model").content
        url = f"/online-drift/parents/{job_id}/evaluate"
        response = client.post(url, json=body)
        assert response.status_code == 200, response.text
        reports.append(response.json()["report"])
        assert reports[0]["parent_binding"]["run_state_sha256"] == _digest(app.state.manager.get(job_id))
        assert len(client.get("/jobs").json()["jobs"]) == 1
    reopened = create_app(jobs_dir=jobs)
    with TestClient(reopened) as client:
        response = client.post(url, json=body)
        assert response.status_code == 200, response.text
        reports.append(response.json()["report"])
        assert reports[1]["parent_binding"]["run_state_sha256"] == _digest(reopened.state.manager.get(job_id))
        # This identity binds the current service Run view, not just model
        # bytes. Reopening loads persisted supervision metadata absent from
        # the original in-memory view; do not erase it to stabilize a digest.
        stable = []
        for report in reports:
            content = {key: value for key, value in report.items() if key != "assessment_identity_sha256"}
            assert report["assessment_identity_sha256"] == _digest(content)
            content = copy.deepcopy(content)
            content["parent_binding"].pop("run_state_sha256")
            stable.append(content)
        assert stable[0] == stable[1]
        repeated = client.post(url, json=body)
        assert repeated.status_code == 200, repeated.text
        assert repeated.json()["report"] == reports[1]
        assert reports[1]["parent_binding"]["verified"]
        assert reports[1]["binding_report"]["numeric_input_binding_verified"]
        assert reports[1]["binding_report"]["feature_mapping"] == body["feature_mapping"]
        assert not reports[1]["execution_authorized"]
        assert client.get(f"/jobs/{job_id}/model").content == model
        assert client.post("/online-drift/parents/missing/evaluate", json=body).status_code == 404
        assert client.post(url, json=dict(body, reference_data=order["data_bindings"]["cnn.training_data"])).status_code == 422
        wrong_position = copy.deepcopy(body)
        wrong_position["feature_mapping"][0]["spatial_index"][0] += 1
        assert client.post(url, json=wrong_position).status_code == 422
        (tmp_path / "parent.npz").write_bytes(b"changed old training data")
        failed = client.post(url, json=body)
        assert failed.status_code == 422 and str(tmp_path) not in failed.text
        assert len(client.get("/jobs").json()["jobs"]) == 1


@pytest.mark.parametrize("index", [[True, 0], ["0", 0], [-1, 0], [], [0, 0, 0, 0]])
def test_indices_schema_strict(tmp_path, index):
    arrays = _dataset(tmp_path / "data.npz")
    params = _request(tmp_path / "data.npz")["recipe_snapshot"]["nodes"][0]["parameters"]
    body = windows(tmp_path, arrays, params)
    body["feature_mapping"][0]["spatial_index"] = copy.deepcopy(index)
    with pytest.raises(ValueError):
        ParentCNNDriftRequest(**body)
