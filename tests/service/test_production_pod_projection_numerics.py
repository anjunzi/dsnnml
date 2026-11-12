"""Actual unified projection identity, independent input/Shape facts, no dispatch."""

import copy
import json

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.model_graph import ModelGraph
from dsnnml.service import pod_projection_worker as worker
from dsnnml.service.app import create_app
from dsnnml.service.pod_projection_inspection import inspect_projection_from_artifacts
from dsnnml.service.production_pod_numerics import production_pod_numerics
from dsnnml.service.production_pod_observations import production_pod_observations
from examples.pod_projection_preflight.prepare_request import build_request
from tests.service.test_production_pod_observations import forbid_numeric


def order(tmp_path):
    build_request(tmp_path / "data")
    return json.loads((tmp_path / "data/production-order.json").read_text(encoding="utf-8"))


def checked(client, body, *, ready=False):
    response = client.post("/production-orders/validate", json=body)
    assert response.status_code == 200, response.text
    assert client.get("/jobs").json()["jobs"] == []
    assert client.get("/production-orders").json()["orders"] == []
    assert response.json()["submission_ready"] is ready
    return response.json()


def test_generated_order_matches_independent_http_without_parent_projection(tmp_path, monkeypatch):
    body = order(tmp_path)
    fixed = json.loads((tmp_path / "data/request.json").read_text(encoding="utf-8"))
    before = {p.name: p.read_bytes() for p in (tmp_path / "data").iterdir()}
    def forbidden(*args, **kwargs):
        pytest.fail("preflight must not dispatch")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        forbid_numeric(monkeypatch)
        standalone = client.post("/pod-projections/validate", json=fixed)
        assert standalone.status_code == 200, standalone.text
        result = checked(client, body, ready=True)
        report = result["pod_numerical_validation"]
        assert report["status"] == "passed" and report["component"] == "PODProjection"
        assert report["report"] == standalone.json()
        assert report["projection_artifact_identity_verified"] and report["numerical_prerequisites_verified"]
        assert not report["full_execution_verified"] and result["valid"]
        assert not report["report"]["rollout_performed"]
        assert result["shape_validation"]["status"] == "passed"
        assert not result["shape_validation"]["specialized_observation"]["projection_artifact_identity_verified"]
        assert next(item for item in result["checks"] if item["name"] == "pod_inputs")["status"] == "passed"
        assert next(item for item in result["checks"] if item["name"] == "pod_numerics")["details"]["projection_artifact_identity_verified"]
    assert not (tmp_path / "jobs/.pod-projections").exists()
    assert before == {p.name: p.read_bytes() for p in (tmp_path / "data").iterdir()}


def test_well_formed_wrong_digest_blocks_only_numeric_stage(tmp_path):
    body = order(tmp_path)
    body["data_bindings"]["pod.trajectory"]["metadata"]["projection_sha256"] = "0" * 64
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        result = checked(client, body)
    assert not result["valid"] and result["shape_validation"]["status"] == "passed"
    assert all(item["valid"] for item in result["dataset_validations"])
    assert next(item for item in result["checks"] if item["name"] == "pod_inputs")["status"] == "passed"
    report = result["pod_numerical_validation"]
    assert report["status"] == "failed" and report["report"] is None
    assert not report["projection_artifact_identity_verified"]
    assert any(item["code"] == "POD_PROJECTION_INSPECTION_INVALID" for item in result["error_items"])


@pytest.mark.parametrize("fault", ["node", "checksum", "duplicate", "extra_binding", "dimension", "bool_dimension",
    "steps", "shape", "budget", "period", "identity", "version", "metadata"])
def test_observation_and_worker_report_must_match_atomically(tmp_path, monkeypatch, fault):
    body = order(tmp_path)
    graph = ModelGraph.from_dict(body["recipe_snapshot"])
    observation = production_pod_observations(graph, body["data_bindings"])
    fixed = json.loads((tmp_path / "data/request.json").read_text(encoding="utf-8"))
    report = inspect_projection_from_artifacts(**fixed)
    if fault == "node":
        observation["node_id"] = "other"
    elif fault == "checksum":
        observation["input_evidence"][0]["artifact_checksum"] = "sha256:" + "0" * 64
    elif fault == "duplicate":
        observation["input_evidence"].append(copy.deepcopy(observation["input_evidence"][0]))
    elif fault == "extra_binding":
        body["data_bindings"]["pod.extra"] = fixed["basis"]
    elif fault == "dimension":
        observation["task_dimensions"]["states"] = 3
    elif fault == "bool_dimension":
        observation["task_dimensions"]["inputs"] = True
    elif fault == "steps":
        observation["array_shapes"]["pod.trajectory.controls"][0] = 4
    elif fault == "shape":
        observation["array_shapes"]["pod.source.A"] = [1, 4]
    elif fault == "budget":
        observation["budget_evidence"]["multiply_adds"] += 1
    elif fault == "period":
        report["sample_period_seconds"] = .5
    elif fault == "identity":
        report["artifact_sha256"] = "0" * 64
    elif fault == "version":
        report["trajectory"]["version"] = "changed"
    else:
        report["source"]["metadata"]["coordinate_frame"] = "changed"
    calls = []
    def returned(**kwargs):
        calls.append(1)
        return report
    monkeypatch.setattr("dsnnml.service.production_pod_numerics.inspect_projection_isolated", returned)
    result = production_pod_numerics(graph, body["data_bindings"], observation, inputs_valid=True)
    assert result["status"] == "failed" and result["report"] is None
    assert result["error_codes"] == ["POD_NUMERICAL_EVIDENCE_MISMATCH"]
    assert not result["projection_artifact_identity_verified"] and not result["numerical_prerequisites_verified"]
    assert bool(calls) is (fault not in {"node", "checksum", "duplicate", "extra_binding"})


@pytest.mark.parametrize("fault", ["checksum", "observation_busy"])
def test_failed_or_unverified_input_skips_projection_worker(tmp_path, monkeypatch, fault):
    from dsnnml.service import production_pod_observations as observations

    body = order(tmp_path)
    if fault == "checksum":
        body["data_bindings"]["pod.source"]["checksum"] = "sha256:" + "0" * 64
    monkeypatch.setattr("dsnnml.service.production_pod_numerics.inspect_projection_isolated",
        lambda **kwargs: pytest.fail("unverified input must not spawn"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        if fault == "observation_busy":
            assert observations._SLOT.acquire(blocking=False)
        try:
            result = checked(client, body)
        finally:
            if fault == "observation_busy":
                observations._SLOT.release()
    assert result["pod_numerical_validation"]["status"] == "not_applicable"
    assert result["pod_numerical_validation"]["report"] is None


@pytest.mark.parametrize("code,status,valid", [("BUSY", "warning", True), ("TIMEOUT", "warning", True),
                                               ("INVALID", "failed", False)])
def test_worker_errors_are_aggregate_http200_not_success(tmp_path, monkeypatch, code, status, valid):
    body = order(tmp_path)
    def failed(**kwargs):
        raise worker.ProjectionEvaluationError("POD_PROJECTION_INSPECTION_" + code, "private path")
    monkeypatch.setattr("dsnnml.service.production_pod_numerics.inspect_projection_isolated", failed)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        result = checked(client, body)
    assert result["valid"] is valid and "private path" not in str(result)
    report = result["pod_numerical_validation"]
    assert report["status"] == status and report["report"] is None
    assert not report["projection_artifact_identity_verified"]
    items = result["warning_items"] if valid else result["error_items"]
    assert next(item for item in items if item["code"] == "POD_PROJECTION_INSPECTION_" + code)["retryable"] is (code == "BUSY")


def test_actual_shared_slot_busy_preserves_shape_without_spawning(tmp_path, monkeypatch):
    body = order(tmp_path)
    monkeypatch.setattr(worker.subprocess, "run", lambda *args, **kwargs: pytest.fail("busy must not spawn"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert worker._SLOT.acquire(blocking=False)
        try:
            result = checked(client, body)
        finally:
            worker._SLOT.release()
    assert result["valid"] and result["shape_validation"]["status"] == "passed"
    assert result["pod_numerical_validation"]["status"] == "warning"
    assert not result["pod_numerical_validation"]["projection_artifact_identity_verified"]
