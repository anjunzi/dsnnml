"""Minimum CPU lifecycle for the fixed derived POD/custom GNN composition."""
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.algorithm_definition import validate_algorithm_definition
from dsnnml.models.gnn_designed import gnn_config_from_snapshot
from dsnnml.service.app import create_app
from tests.domain.test_algorithm_definition import draft
from tests.service import test_gnn_candidate_api as candidates
from tests.service import test_gnn_designed_chain as designed
from tests.service import test_gnn_snapshot_api as snapshots


def request(root, **kwargs):
    body = designed.request(root, **kwargs)
    node = next(n for n in body["recipe_snapshot"]["nodes"] if n["component"] == "PODReducer")
    raw = draft("PODReducer")
    raw["configuration"].update(n_modes=node["parameters"].get("n_modes"),
                                energy_threshold=node["parameters"].get("energy_threshold", .99))
    node["parameters"] = {"component_definition": validate_algorithm_definition(raw, require_digest=False)}
    return body


def assert_native_identity(root):
    paths = list(root.rglob("gnn_field.pt"))
    assert paths
    for path in paths:
        payload = torch.load(path, map_location="cpu", weights_only=True)
        pinned = payload["pod"]["component_definition"]
        assert validate_algorithm_definition(pinned) == pinned
        assert pinned["base_component"] == "PODReducer" and pinned["component_version"] == "1"
        modes = pinned["configuration"]["n_modes"]
        assert modes is None or modes == payload["pod"]["config"]["n_modes"]


@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_cpu_candidate_and_fresh_retrain(tmp_path, monkeypatch, aggregator):
    monkeypatch.setattr(candidates, "request", request)
    candidates.test_real_process_candidate_preflight_delivery_and_fresh_retrain(tmp_path, "cpu", aggregator, False)
    assert_native_identity(tmp_path)


@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_cpu_candidate_epoch_retry(tmp_path, monkeypatch, aggregator):
    monkeypatch.setattr(candidates, "request", lambda root, **kw: request(root, **dict(kw, aggregator=aggregator)))
    candidates.test_own_epoch_retry_and_other_candidate_isolation(tmp_path, monkeypatch, False)
    assert_native_identity(tmp_path)


@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_cpu_ordinary_epoch_retry(tmp_path, monkeypatch, aggregator):
    monkeypatch.setattr(snapshots, "request", lambda root, **kw: request(root, **dict(kw, aggregator=aggregator)))
    snapshots.test_native_save_failure_preserves_final_epoch_for_retry(tmp_path, monkeypatch, False, None)
    assert_native_identity(tmp_path)


@pytest.mark.parametrize("aggregator", ["sage", "gat"])
def test_cpu_native_and_onnx(tmp_path, monkeypatch, aggregator):
    monkeypatch.setattr(snapshots, "request", request)
    monkeypatch.setattr(snapshots, "GNNTopologyConfig", lambda **kw: gnn_config_from_snapshot(kw))
    snapshots.test_real_graph_exports_portable_snapshot_without_opening_candidates(tmp_path, "cpu", aggregator, False)
    assert_native_identity(tmp_path)


def test_cpu_automatic_rank_native_and_onnx(tmp_path, monkeypatch):
    def automatic(root, **kwargs):
        body = request(root, **kwargs)
        node = next(n for n in body["recipe_snapshot"]["nodes"] if n["component"] == "PODReducer")
        raw = node["parameters"]["component_definition"]
        raw.pop("definition_sha256")
        raw["configuration"]["n_modes"] = None
        node["parameters"]["component_definition"] = validate_algorithm_definition(raw, require_digest=False)
        return body

    monkeypatch.setattr(snapshots, "request", automatic)
    monkeypatch.setattr(snapshots, "GNNTopologyConfig", lambda **kw: gnn_config_from_snapshot(kw))
    snapshots.test_real_graph_exports_portable_snapshot_without_opening_candidates(tmp_path, "cpu", "sage", False)
    assert_native_identity(tmp_path)


@pytest.mark.parametrize("problem", ["gpu", "pinn", "hpo", "decoder", "duplicate", "digest", "preset_gnn"])
def test_reject_before_job(tmp_path, problem):
    body = request(tmp_path, device="cuda:0" if problem == "gpu" else "cpu", pinn=problem == "pinn")
    nodes = {n["component"]: n.setdefault("parameters", {}) for n in body["recipe_snapshot"]["nodes"]}
    if problem == "pinn":
        nodes["PINNConstraint"]["lambda_pde"] = 0
    if problem == "hpo":
        nodes["GNNTopologyModel"]["hpo"] = {}
    elif problem == "decoder":
        nodes["PODDecoder"]["basis_path"] = "other.pt"
    elif problem == "duplicate":
        nodes["PODReducer"]["n_modes"] = 3
    elif problem == "digest":
        nodes["PODReducer"]["component_definition"]["definition_sha256"] = "0" * 64
    elif problem == "preset_gnn":
        nodes["GNNTopologyModel"].pop("component_definition")
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        result = client.post("/production-orders", json=body)
        assert result.status_code == 422, result.text
        assert client.get("/jobs").json()["jobs"] == []
