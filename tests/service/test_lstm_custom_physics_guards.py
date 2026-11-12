"""Custom fixed-physics public admission and direct-source fail-closed checks."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service import test_lstm_pinn_candidate_guards as guards
from tests.service.test_lstm_custom_physics_api import request


@pytest.mark.parametrize("mutation", ["corrupt", "missing", "fingerprint", "state", "data", "parent_recipe"])
def test_custom_physics_invalid_retry_never_trains(tmp_path, monkeypatch, mutation):
    monkeypatch.setattr(guards, "request", request)
    guards.test_corrupt_physics_retry_never_restarts_training(tmp_path, monkeypatch, mutation)


def test_custom_physics_candidate_cpu_and_rules_before_queue(tmp_path, monkeypatch):
    monkeypatch.setattr(guards, "request", request)
    guards.test_http_cpu_and_rule_guards_do_not_queue_jobs(tmp_path, monkeypatch)


@pytest.mark.parametrize("mode", ["unknown", "missing_variable", "diagnostic", "weight", "dynamic", "definition", "duplicate"])
def test_custom_physics_ordinary_invalid_graph_before_queue(tmp_path, mode):
    raw = request(tmp_path)
    physics, network = raw["recipe_snapshot"]["nodes"]
    if mode == "unknown":
        physics["parameters"]["equations"] = ["arbitrary_pde"]
    elif mode == "missing_variable":
        physics["parameters"]["equations"] = ["sfc_consistency"]
    elif mode == "diagnostic":
        physics["parameters"]["equations"] = ["mass_conservation"]
    elif mode == "weight":
        physics["parameters"]["lambda_pde"] = 0
    elif mode == "dynamic":
        physics["parameters"]["weight_strategy"] = "gradnorm"
    elif mode == "definition":
        network["parameters"]["component_definition"]["component_version"] = "changed"
    else:
        raw["recipe_snapshot"]["nodes"].append(dict(physics, node_id="extra"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=lambda ctx: pytest.fail("invalid graph queued"))) as client:
        response = client.post("/production-orders", json=raw)
        assert response.status_code == 422, response.text
        assert client.get("/jobs").json()["jobs"] == []
