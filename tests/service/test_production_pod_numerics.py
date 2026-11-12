"""Order-bound numerical prerequisites, isolated from Shape and final admission."""

import copy
import json

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.service.app import create_app
from dsnnml.service.pod_identification_execution import inspect_identification_from_artifacts
from dsnnml.service.pod_projection_worker import ProjectionEvaluationError
from dsnnml.service.production_pod_numerics import production_pod_numerics
from dsnnml.service.production_pod_observations import production_pod_observations
from tests.service.test_pod_identification_order import order
from tests.service.test_production_pod_observations import forbid_numeric, projection_order


def request_and_observation(tmp_path):
    body = order(tmp_path)
    graph = ModelGraph.from_dict(body["recipe_snapshot"])
    observation = production_pod_observations(graph, body["data_bindings"])
    return body, graph, observation


def checked(client, body, *, ready=False):
    response = client.post("/production-orders/validate", json=body)
    assert response.status_code == 200, response.text
    report = response.json()
    assert report["submission_ready"] is ready
    assert client.get("/jobs").json()["jobs"] == []
    assert client.get("/production-orders").json()["orders"] == []
    return report


def test_real_order_report_matches_explicit_inspection_and_preserves_shape(tmp_path, monkeypatch):
    body = order(tmp_path)
    refs = body["data_bindings"]
    fixed = dict(basis=refs["identify.basis"], training=[refs["identify.training_0"]],
        evaluation=[refs["identify.evaluation_0"]], sample_period_seconds=.25)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        forbid_numeric(monkeypatch)
        monkeypatch.setattr(np.linalg, "svd", lambda *args, **kwargs: pytest.fail("no parent SVD"))
        expected = client.post("/pod-identifications/validate", json=fixed)
        assert expected.status_code == 200, expected.text
        report = checked(client, body, ready=True)
        numerical = report["pod_numerical_validation"]
        assert numerical["status"] == "passed" and numerical["report"] == expected.json()
        assert numerical["numerical_prerequisites_verified"] and not numerical["full_execution_verified"]
        assert numerical["node_id"] == "identify" and report["valid"]
        assert report["shape_validation"]["status"] == "passed"
        assert not report["shape_validation"]["specialized_observation"]["numerical_admission_verified"]
        assert next(item for item in report["checks"] if item["name"] == "pod_numerics")["status"] == "passed"
        assert not (tmp_path / "jobs/.pod-identifications").exists()
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir() if p.is_file()}


def test_valid_shapes_and_files_do_not_hide_rank_deficiency(tmp_path):
    body = order(tmp_path)
    ref = body["data_bindings"]["identify.training_0"]
    path = ArtifactRef.from_value(ref).local_path()
    with np.load(path, allow_pickle=False) as archive:
        arrays = {name: archive[name] for name in archive.files}
    arrays["controls"][:] = 1
    np.savez(path, **arrays)
    ref.update(ArtifactRef.from_local_file(ref["artifact_id"], path, kind="dataset", format="npz",
        version=ref["version"], metadata=ref["metadata"]).to_dict())
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        report = checked(client, body)
    assert all(item["valid"] for item in report["dataset_validations"])
    assert next(item for item in report["checks"] if item["name"] == "pod_inputs")["status"] == "passed"
    assert report["shape_validation"]["status"] == "passed"
    assert not report["valid"]
    assert report["pod_numerical_validation"]["status"] == "failed"
    assert report["pod_numerical_validation"]["report"] is None
    assert any(item["code"] == "POD_IDENTIFICATION_INSPECTION_INVALID" for item in report["error_items"])


@pytest.mark.parametrize("fault", ["checksum", "group", "observation_busy"])
def test_unverified_inputs_skip_numeric_worker(tmp_path, monkeypatch, fault):
    from dsnnml.service import production_pod_observations as observations

    body = order(tmp_path)
    if fault == "checksum":
        body["data_bindings"]["identify.basis"]["checksum"] = "sha256:" + "0" * 64
    elif fault == "group":
        body["data_bindings"]["identify.evaluation_0"]["metadata"]["group_id"] = "experiment-train"
    monkeypatch.setattr("dsnnml.service.production_pod_numerics.inspect_identification_isolated",
        lambda **kwargs: pytest.fail("bad inputs must not spawn"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        if fault == "observation_busy":
            assert observations._SLOT.acquire(blocking=False)
        try:
            report = checked(client, body)
        finally:
            if fault == "observation_busy":
                observations._SLOT.release()
    numerical = report["pod_numerical_validation"]
    assert numerical["status"] == "not_applicable" and numerical["report"] is None
    assert not numerical["numerical_prerequisites_verified"]


@pytest.mark.parametrize("code,status,valid", [("BUSY", "warning", True), ("TIMEOUT", "warning", True),
                                               ("INVALID", "failed", False)])
def test_worker_failure_has_explicit_aggregate_status(tmp_path, monkeypatch, code, status, valid):
    body = order(tmp_path)

    def failed(**kwargs):
        raise ProjectionEvaluationError("POD_IDENTIFICATION_INSPECTION_" + code, "injected private path")

    monkeypatch.setattr("dsnnml.service.production_pod_numerics.inspect_identification_isolated", failed)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        report = checked(client, body)
    assert report["valid"] is valid
    assert report["pod_numerical_validation"]["status"] == status
    assert report["pod_numerical_validation"]["report"] is None
    assert "private path" not in str(report)
    items = report["warning_items"] if valid else report["error_items"]
    item = next(item for item in items if item["code"] == "POD_IDENTIFICATION_INSPECTION_" + code)
    assert item["retryable"] is (code == "BUSY")


@pytest.mark.parametrize("fault", ["node", "checksum", "duplicate", "width", "steps", "budget", "version"])
def test_observation_and_numeric_evidence_mismatch_fails_atomically(tmp_path, monkeypatch, fault):
    body, graph, observation = request_and_observation(tmp_path)
    refs = body["data_bindings"]
    numeric = inspect_identification_from_artifacts(refs["identify.basis"], [refs["identify.training_0"]],
        [refs["identify.evaluation_0"]], sample_period_seconds=.25)
    original = copy.deepcopy((body, observation, numeric))
    if fault == "node":
        observation["node_id"] = "wrong"
    elif fault == "checksum":
        observation["input_evidence"][0]["artifact_checksum"] = "sha256:" + "0" * 64
    elif fault == "duplicate":
        observation["input_evidence"].append(copy.deepcopy(observation["input_evidence"][0]))
    elif fault == "width":
        observation["task_dimensions"]["inputs"] = 2
    elif fault == "steps":
        observation["task_dimensions"]["training_trajectory_steps"] = [4]
    elif fault == "budget":
        observation["budget_evidence"]["estimated_work"] += 1
    else:
        numeric["evaluation"][0]["version"] = "changed"
    calls = []
    def returned(**kwargs):
        calls.append(1)
        return numeric
    monkeypatch.setattr("dsnnml.service.production_pod_numerics.inspect_identification_isolated", returned)
    result = production_pod_numerics(graph, refs, observation, inputs_valid=True)
    assert result["status"] == "failed" and result["report"] is None
    assert result["error_codes"] == ["POD_NUMERICAL_EVIDENCE_MISMATCH"]
    assert not result["numerical_prerequisites_verified"]
    assert bool(calls) is (fault not in {"node", "checksum", "duplicate"})
    assert body == original[0]


def test_projection_does_not_execute_identification_or_accept_client_report(tmp_path, monkeypatch):
    body = projection_order(tmp_path)
    monkeypatch.setattr("dsnnml.service.production_pod_numerics.inspect_identification_isolated",
        lambda **kwargs: pytest.fail("projection must not run identification"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        report = checked(client, body, ready=True)
        assert report["pod_numerical_validation"]["component"] == "PODProjection"
        assert report["pod_numerical_validation"]["projection_artifact_identity_verified"]
        assert any(item["name"] == "pod_numerics" for item in report["checks"])
        injected = {**body, "pod_numerical_validation": {"numerical_prerequisites_verified": True}}
        assert client.post("/production-orders/validate", json=injected).status_code == 422


def test_numbered_trajectories_keep_order_and_independence(tmp_path):
    from tests.models.test_pod_identification import trajectory

    body = order(tmp_path)
    ref = body["data_bindings"]["identify.training_0"]
    path = tmp_path / "second-training.npz"
    np.savez(path, **trajectory(-4, [1, -2, 3, 0]))
    body["data_bindings"]["identify.training_1"] = ArtifactRef.from_local_file("train-second", path,
        kind="dataset", format="npz", version=ref["version"], metadata=ref["metadata"]).to_dict()
    body["recipe_snapshot"]["nodes"][0]["input_ports"] = ["evaluation_0", "training_1", "basis", "training_0"]
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        report = checked(client, body, ready=True)
    assert report["valid"]
    numerical = report["pod_numerical_validation"]["report"]
    assert numerical["design"]["trajectory_count"] == 2
    assert numerical["design"]["transition_count"] == 7
    assert [value["artifact_id"] for value in numerical["training"]] == [ref["artifact_id"], "train-second"]
    assert report["shape_validation"]["task_dimensions"]["training_trajectory_steps"] == [3, 4]


def test_actual_shared_numeric_slot_busy_preserves_input_and_shape_results(tmp_path, monkeypatch):
    from dsnnml.service import pod_projection_worker as worker

    body = order(tmp_path)
    monkeypatch.setattr(worker.subprocess, "run", lambda *args, **kwargs: pytest.fail("busy must not spawn"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert worker._SLOT.acquire(blocking=False)
        try:
            report = checked(client, body)
        finally:
            worker._SLOT.release()
    assert report["valid"] and report["shape_validation"]["status"] == "passed"
    assert report["pod_numerical_validation"]["status"] == "warning"
    assert report["pod_numerical_validation"]["report"] is None
    assert worker._SLOT.acquire(blocking=False)
    worker._SLOT.release()


def test_generated_complete_order_is_preflighted_without_dispatch(tmp_path):
    from examples.pod_identification_preflight.prepare_request import build_request

    directory = tmp_path / "data"
    build_request(directory)
    body = json.loads((directory / "production-order.json").read_text(encoding="utf-8"))
    before = {p.name: p.read_bytes() for p in directory.iterdir()}
    def forbidden(*args, **kwargs):
        pytest.fail("example must not dispatch")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        result = checked(client, body, ready=True)
        assert result["valid"] and result["pod_numerical_validation"]["status"] == "passed"
        assert result["pod_numerical_validation"]["report"]["design"]["transition_count"] == 3
    assert before == {p.name: p.read_bytes() for p in directory.iterdir()}
