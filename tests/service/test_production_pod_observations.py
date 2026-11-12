"""Actual pinned input observations, never numerical projection or fitting."""

import copy

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.service.app import create_app
from dsnnml.service.production_pod_observations import production_pod_observations
from tests.service.test_pod_identification_order import order as identification_order
from tests.service.test_pod_projection_order import order as projection_order


def forbid_numeric(monkeypatch):
    def forbidden(*args, **kwargs):
        pytest.fail("input observation must not fit, project, construct or simulate")
    monkeypatch.setattr("dsnnml.service.pod_identification_execution.identify_pod_dynamics", forbidden)
    monkeypatch.setattr("dsnnml.service.pod_projection_build.build_pod_projection_artifact", forbidden)
    monkeypatch.setattr("dsnnml.service.pod_projection_build.PODReducer.__init__", forbidden)
    monkeypatch.setattr("dsnnml.service.pod_projection_build.StateSpaceModel.__init__", forbidden)
    monkeypatch.setattr(np.linalg, "lstsq", forbidden)
    monkeypatch.setattr("dsnnml.models.reduction.pod_projection.expm", forbidden)


@pytest.mark.parametrize("factory,mode", [(projection_order, "project"), (identification_order, "identify")])
def test_http_observes_real_files_without_fit_or_claiming_execution(tmp_path, monkeypatch, factory, mode):
    body = factory(tmp_path)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        forbid_numeric(monkeypatch)
        response = client.post("/production-orders/validate", json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        assert result["valid"] and result["submission_ready"], result
        assert len(result["dataset_validations"]) == 3
        assert all(item["valid"] for item in result["dataset_validations"])
        assert all(not item["observed"]["whole_order_admission_verified"] for item in result["dataset_validations"])
        coverage = next(item for item in result["checks"] if item["name"] == "datasets")["details"]
        assert coverage["unverified_count"] == 0
        assert coverage["single_file_unverified_count"] == coverage["specialized_verified_count"] == 3
        shape = result["shape_validation"]
        assert shape["status"] == "passed", shape
        observation = shape["specialized_observation"]
        assert observation["status"] == "passed" and len(observation["input_evidence"]) == 3
        assert not observation["numerical_admission_verified"]
        assert not observation["projection_artifact_identity_verified"]
        dims = dict(states=2, pod_modes=1, inputs=1, outputs=1)
        if mode == "identify":
            dims["training_trajectory_steps"] = [3]
        assert shape["task_dimensions"] == dims
        node = body["recipe_snapshot"]["nodes"][0]
        direct = client.post("/model-architectures/infer-shapes", json=dict(component=node["component"],
            parameters=node["parameters"], mode=mode, task_dimensions=dims))
        assert direct.status_code == 200, direct.text
        assert shape["report"] == direct.json()
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()} == before


@pytest.mark.parametrize("factory", [projection_order, identification_order])
@pytest.mark.parametrize("fault", ["checksum", "remote", "missing", "cross_shape", "object"])
def test_bad_observation_never_retains_partial_success(tmp_path, monkeypatch, factory, fault):
    body = factory(tmp_path)
    graph = ModelGraph.from_dict(body["recipe_snapshot"])
    bindings = body["data_bindings"]
    binding = graph.nodes[0].node_id + ".basis"
    ref = bindings[binding]
    if fault == "checksum":
        ref["checksum"] = "sha256:" + "0" * 64
    elif fault == "remote":
        ref["uri"] = "https://invalid.example/basis.npz"
    elif fault == "missing":
        del bindings[binding]
    else:
        path = ArtifactRef.from_value(ref).local_path()
        values = dict(basis=np.ones((3, 1)), mean=np.zeros(3))
        if fault == "object":
            values["basis"] = np.array([[object()]], dtype=object)
        np.savez(path, **values)
        bindings[binding] = ArtifactRef.from_local_file(ref["artifact_id"], path, kind="dataset", format="npz",
            version=ref["version"], metadata=ref["metadata"]).to_dict()
    forbid_numeric(monkeypatch)
    result = production_pod_observations(graph, bindings)
    assert result["status"] == "warning", result
    assert result["error_codes"] == ["POD_SHAPE_OBSERVATION_INVALID"]
    assert result["input_evidence"] == [] and result["task_dimensions"] == {} and result["array_shapes"] == {}
    assert str(tmp_path) not in str(result)


@pytest.mark.parametrize("fault", ["group", "numeric_duplicate", "budget", "time"])
def test_identification_existing_group_time_and_total_budget_guards_are_reused(tmp_path, monkeypatch, fault):
    body = identification_order(tmp_path)
    bindings = body["data_bindings"]
    evaluation = bindings["identify.evaluation_0"]
    if fault == "group":
        evaluation["metadata"]["group_id"] = "experiment-train"
    elif fault == "budget":
        monkeypatch.setattr("dsnnml.service.pod_identification_execution.TOTAL_ESTIMATED_WORK_LIMIT", 60)
    else:
        original = bindings["identify.training_0"] if fault == "numeric_duplicate" else evaluation
        with np.load(ArtifactRef.from_value(original).local_path(), allow_pickle=False) as archive:
            arrays = {name: archive[name] for name in archive.files}
        if fault == "time":
            arrays["times_seconds"][1] += .01
        path = tmp_path / "changed-evaluation.npz"
        np.savez(path, **dict(reversed(list(arrays.items()))))
        bindings["identify.evaluation_0"] = ArtifactRef.from_local_file("changed", path,
            kind="dataset", format="npz", metadata=evaluation["metadata"]).to_dict()
    forbid_numeric(monkeypatch)
    result = production_pod_observations(ModelGraph.from_dict(body["recipe_snapshot"]), bindings)
    assert result["status"] == "warning" and not result["input_evidence"]


def test_independent_trajectory_order_and_evaluation_do_not_enter_training_shape(tmp_path, monkeypatch):
    from tests.models.test_pod_identification import trajectory

    body = identification_order(tmp_path)
    path = tmp_path / "training-1.npz"
    np.savez(path, **trajectory(4, [2, 1, 0, -1]))
    ref = body["data_bindings"]["identify.training_0"]
    body["data_bindings"]["identify.training_1"] = ArtifactRef.from_local_file("train-second", path,
        kind="dataset", format="npz", metadata=copy.deepcopy(ref["metadata"])).to_dict()
    body["recipe_snapshot"]["nodes"][0]["input_ports"] = ["evaluation_0", "training_1", "basis", "training_0"]
    forbid_numeric(monkeypatch)
    result = production_pod_observations(ModelGraph.from_dict(body["recipe_snapshot"]), body["data_bindings"])
    assert result["status"] == "passed", result
    assert result["task_dimensions"]["training_trajectory_steps"] == [3, 4]
    assert result["array_shapes"]["identify.evaluation_0.controls"] == [3, 1]
    assert result["array_shapes"]["identify.training_1.states"] == [5, 2]


def test_busy_observation_does_not_read_or_enqueue(tmp_path, monkeypatch):
    from dsnnml.service import production_pod_observations as module

    body = identification_order(tmp_path)
    monkeypatch.setattr(module, "_observe", lambda *args: pytest.fail("busy must not read"))
    assert module._SLOT.acquire(blocking=False)
    try:
        report = module.production_pod_observations(ModelGraph.from_dict(body["recipe_snapshot"]), body["data_bindings"])
    finally:
        module._SLOT.release()
    assert report["error_codes"] == ["POD_SHAPE_OBSERVATION_BUSY"] and report["status"] == "warning"
    assert module._SLOT.acquire(blocking=False)
    module._SLOT.release()


@pytest.mark.parametrize("factory", [projection_order, identification_order])
def test_http_failed_observation_and_client_injection_are_not_success(tmp_path, monkeypatch, factory):
    body = factory(tmp_path)
    prefix = body["recipe_snapshot"]["nodes"][0]["node_id"]
    body["data_bindings"][prefix + ".basis"]["checksum"] = "sha256:" + "0" * 64
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        forbid_numeric(monkeypatch)
        response = client.post("/production-orders/validate", json=body)
        assert response.status_code == 200, response.text
        result = response.json()
        assert not result["submission_ready"]
        shape = result["shape_validation"]
        assert shape["status"] == "warning" and shape["report"] is None
        assert shape["specialized_observation"]["status"] == "warning"
        assert shape["specialized_observation"]["input_evidence"] == []
        assert shape["dataset_evidence"] == []
        injected = {**body, "specialized_observation": {"status": "passed", "task_dimensions": {"states": 2}}}
        assert client.post("/production-orders/validate", json=injected).status_code == 422
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []
