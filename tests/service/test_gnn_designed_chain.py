"""Authorized minimum CPU lifecycle of controlled SAGE/GAT components."""
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.gnn_architecture import STRUCTURAL_FIELDS, validate_gnn_definition
from dsnnml.models.gnn_designed import gnn_config_from_snapshot
from dsnnml.service.app import create_app
from tests.domain.test_gnn_architecture import draft
from tests.service import test_gnn_candidate_api as candidates
from tests.service import test_gnn_snapshot_api as snapshots

_original_request = snapshots.request


def request(root, **kwargs):
    body = _original_request(root, **kwargs)
    parameters = next(n["parameters"] for n in body["recipe_snapshot"]["nodes"] if n["component"] == "GNNTopologyModel")
    definition = validate_gnn_definition(draft(parameters["aggregator"]), require_digest=False)
    for field in STRUCTURAL_FIELDS:
        parameters.pop(field, None)
    parameters["component_definition"] = definition
    return body


@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_custom_cpu_candidate_assessment_and_retrain(tmp_path, monkeypatch, aggregator):
    monkeypatch.setattr(candidates, "request", request)
    candidates.test_real_process_candidate_preflight_delivery_and_fresh_retrain(tmp_path, "cpu", aggregator, False)


@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_custom_cpu_candidate_epoch_retry(tmp_path, monkeypatch, aggregator):
    monkeypatch.setattr(candidates, "request", lambda root, **kwargs: request(root, **dict(kwargs, aggregator=aggregator)))
    candidates.test_own_epoch_retry_and_other_candidate_isolation(tmp_path, monkeypatch, False)


@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_custom_cpu_ordinary_epoch_retry(tmp_path, monkeypatch, aggregator):
    monkeypatch.setattr(snapshots, "request", lambda root, **kwargs: request(root, **dict(kwargs, aggregator=aggregator)))
    snapshots.test_native_save_failure_preserves_final_epoch_for_retry(tmp_path, monkeypatch, False, None)


@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_custom_cpu_snapshot_and_onnx(tmp_path, monkeypatch, aggregator):
    monkeypatch.setattr(snapshots, "request", request)
    monkeypatch.setattr(snapshots, "GNNTopologyConfig", lambda **kwargs: gnn_config_from_snapshot(kwargs))
    snapshots.test_real_graph_exports_portable_snapshot_without_opening_candidates(tmp_path, "cpu", aggregator, False)


def test_design_is_read_only(tmp_path, monkeypatch):
    from dsnnml.models.gnn_topology import GNNTopologyModel

    def forbidden(*args, **kwargs):
        raise AssertionError("design must not construct model")

    monkeypatch.setattr(GNNTopologyModel, "__init__", forbidden)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        catalog = client.get("/capabilities/component-designs").json()["definitions"]
        assert any(x["base_component"] == "GNNTopologyModel" for x in catalog)
        response = client.post("/component-definitions/validate", json={"definition": draft()})
        assert response.json()["valid"], response.text
        response = client.post("/component-definitions/gnn/plan", json={"definition": response.json()["definition"],
            "cond_dim": 2, "n_rings": 3, "n_sectors": 4, "n_vars": 1, "pod_modes": 3})
        assert response.json()["valid"], response.text
        assert not response.json()["persisted"]
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("mutation", ["gpu", "pinn", "digest", "structure", "hpo", "topology"])
def test_rejection_before_job(tmp_path, mutation):
    body = request(tmp_path, pinn=mutation == "pinn", device="cuda" if mutation == "gpu" else "cpu")
    params = next(n["parameters"] for n in body["recipe_snapshot"]["nodes"] if n["component"] == "GNNTopologyModel")
    if mutation == "digest":
        params["component_definition"]["definition_sha256"] = "0" * 64
    if mutation == "structure":
        params["hidden_dim"] = 8
    if mutation == "hpo":
        params["hpo"] = {}
    if mutation == "topology":
        params["n_rings"] = 1024
    if mutation == "pinn":
        next(node for node in body["recipe_snapshot"]["nodes"]
             if node["component"] == "PINNConstraint")["parameters"]["lambda_pde"] = 0
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=body)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []
