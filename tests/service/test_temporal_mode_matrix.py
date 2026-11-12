"""Read-only cross-path declarations; never substitute for runtime eligibility."""

import json
from pathlib import Path

import onnx  # noqa: F401 -- import before pandas on the tracked Windows/Python 3.8 environment
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_temporal_design_plan import recipe as derived_recipe

ROOT = Path(__file__).resolve().parents[2]


def graph_for(case):
    if case == "derived_temporal":
        return derived_recipe()
    if case == "cnn_temporal":
        path = ROOT / "examples/cnn_temporal_preflight/graph_validation_request.json"
    else:
        directory = {
            "lstm": "minimal_lstm_blackbox", "lstm_pinn": "minimal_lstm_blackbox",
            "temporal": "minimal_same_grid_temporal", "joint": "minimal_joint_temporal",
            "field": "minimal_field_surrogate", "anomaly": "minimal_transformer_anomaly",
            "sac": "minimal_sac_simulation",
        }[case]
        path = ROOT / "sample_data" / directory / "production_order.local.json"
    graph = json.loads(path.read_text(encoding="utf-8"))["recipe_snapshot"]
    if case == "lstm_pinn":
        graph["nodes"].append({"node_id": "physics", "component": "PINNConstraint",
            "kind": "physics_constraint", "parameters": {"target_node": "network",
                "equations": ["mass_conservation"], "lambda_pde": 0.25}})
    return graph


@pytest.fixture
def readonly_client(tmp_path, monkeypatch):
    from dsnnml.models.reduction import PODReducer

    def forbidden(*args, **kwargs):
        pytest.fail("capability matrix must not construct/train a model or schedule a job")

    monkeypatch.setattr(torch.nn.LSTM, "__init__", forbidden)
    monkeypatch.setattr(PODReducer, "fit", forbidden)
    # Keep optional FMU packaging independent of this environment; no FMU is built.
    monkeypatch.setattr("dsnnml.fmu.packaging.available", lambda: False)
    rng = torch.get_rng_state().clone()
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)) as client:
        yield client
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []
    assert torch.equal(rng, torch.get_rng_state())


@pytest.mark.parametrize("case,fresh,candidate,recovery_components,planned_fmu", [
    ("lstm", True, True, {"LSTMBlackbox"}, True),
    ("lstm_pinn", True, False, {"LSTMBlackbox"}, True),
    ("temporal", True, True, {"LSTMBlackbox"}, False),
    ("derived_temporal", True, True, {"LSTMBlackbox"}, False),
    ("joint", True, True, {"JointTemporalField"}, True),
    ("field", True, True, {"FieldSurrogate"}, True),
    ("anomaly", True, True, {"TransformerAnomalyDetector"}, False),
    ("cnn_temporal", True, False, {"LSTMBlackbox"}, False),
    ("sac", True, True, {"SACAgent"}, True),
])
def test_public_training_recovery_and_delivery_matrix(
    readonly_client, case, fresh, candidate, recovery_components, planned_fmu,
):
    response = readonly_client.post("/model-graphs/validate", json={"graph": graph_for(case)})
    assert response.status_code == 200, response.text
    result = response.json()
    assert result["production_ready"], result
    capability = result["training_capabilities"]
    assert capability["scope"] == "graph"
    assert capability["parent_eligibility"] == "not_evaluated"
    modes = {item["operation"]: item for item in capability["modes"]}
    assert modes["new_training"]["initialization_policies"] == (["runtime_policy", "fresh"] if fresh else ["runtime_policy"])
    for mode, supported, endpoint in (
        ("new_training", True, "POST /production-orders"),
        ("retry", True, "POST /jobs/{job_id}/retry"),
        ("retrain", fresh, "POST /jobs/{job_id}/retrain"),
        ("fine_tune", candidate, "POST /jobs/{job_id}/sac-candidates" if case == "sac"
         else "POST /jobs/{job_id}/candidates"),
    ):
        assert modes[mode]["status"] == ("conditional" if supported else "unsupported")
        assert modes[mode]["endpoint"] == (endpoint if supported else None)
    if not fresh:
        assert "此执行路径尚未开放 fresh" in modes["retrain"]["requirements_zh"][0]
    recovery = capability["recovery"]
    assert recovery["checkpoint_eligibility"] == "not_evaluated"
    assert {node["component"] for node in recovery["nodes"] if node["granularities"]} == recovery_components
    for node in recovery["nodes"]:
        if node["component"] in recovery_components:
            assert node["internal_progress_status"] == "conditional"
            assert node["granularities"] == (["completed_episode"] if case == "sac" else ["completed_epoch"])
    delivery = result["delivery_capability"]
    assert delivery["downloadable_formats"] == ["onnx"]
    assert delivery["planned_formats"] == (["fmu"] if planned_fmu else [])
    if case in {"temporal", "derived_temporal"}:
        notes = " ".join(delivery["notes"])
        assert "training_capabilities.recovery" in notes
        assert "restarts from epoch one" not in notes


@pytest.mark.parametrize("parameter,value,epoch", [
    ("epochs", 256, True), ("epochs", 257, False),
    ("batch_size", 1024, True), ("batch_size", 1025, False),
])
def test_same_grid_recovery_budget_does_not_disable_new_training_or_fresh(
    readonly_client, parameter, value, epoch,
):
    graph = graph_for("temporal")
    network = next(node for node in graph["nodes"] if node["component"] == "LSTMBlackbox")
    network["parameters"][parameter] = value
    result = readonly_client.post("/model-graphs/validate", json={"graph": graph}).json()
    assert result["production_ready"], result
    capability = result["training_capabilities"]
    modes = {item["operation"]: item for item in capability["modes"]}
    assert modes["retrain"]["status"] == "conditional"
    recovery = next(node for node in capability["recovery"]["nodes"] if node["component"] == "LSTMBlackbox")
    assert recovery["granularities"] == (["completed_epoch"] if epoch else [])
    assert recovery["internal_progress_status"] == ("conditional" if epoch else "unsupported")
