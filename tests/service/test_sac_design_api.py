"""Read-only SAC design; no environment file, fit, dispatch or optimizer steps."""

import onnx  # noqa: F401 -- Windows native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.execution import GraphExecutionProfile
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.app import create_app
from tests.domain.test_sac_architecture import draft


@pytest.fixture
def client(tmp_path, monkeypatch):
    from dsnnml.models.drl.sac import QCritic, SACAgent, SquashedGaussianActor
    from dsnnml.training import sac_offline

    def forbidden(*a, **k):
        pytest.fail("design must not construct models, read environment, fit or dispatch")
    monkeypatch.setattr(SACAgent, "__init__", forbidden)
    monkeypatch.setattr(SquashedGaussianActor, "__init__", forbidden)
    monkeypatch.setattr(QCritic, "__init__", forbidden)
    monkeypatch.setattr(sac_offline, "fit_sac", forbidden)
    monkeypatch.setattr(sac_offline, "load_control_environment", forbidden)
    app = create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)
    monkeypatch.setattr(app.state.manager._pool, "submit", forbidden)
    with TestClient(app) as client:
        yield client
        assert client.get("/jobs").json()["jobs"] == []
        assert app.state.manager._orders.list() == []


def test_catalog_validation_plan_and_production_gate(client, monkeypatch):
    item = next(x for x in client.get("/capabilities/component-designs").json()["definitions"] if x["base_component"] == "SACAgent")
    assert item["execution_parameter"] == "recipe_snapshot.nodes[].parameters.component_definition"
    assert item["execution_shapes"] == ["sac_simulation_v1"]
    assert item["production_training_supported"] is True and not item["hpo_supported"]
    from dsnnml.domain.component_registry import component_catalog

    catalog = next(x.to_dict() for x in component_catalog() if x.component == "SACAgent")
    schema = catalog["parameter_schema"]
    assert schema["not"] == {"required": ["component_definition", "hidden"]}
    properties = schema["properties"]["component_definition"]["properties"]
    assert set(properties) == set(item["definition_schema"]["properties"])
    assert properties["base_component"]["const"] == "SACAgent"
    widths = properties["architecture"]["properties"]["actor_hidden_dims"]
    assert widths["minItems"] == 1 and widths["maxItems"] == 4
    assert widths["items"]["minimum"] == 1 and widths["items"]["maximum"] == 256
    assert "hidden" in schema["properties"]["component_definition"]["description_zh"]
    response = client.post("/component-definitions/validate", json={"definition": draft()})
    assert response.status_code == 200 and response.json()["valid"] and not response.json()["persisted"]
    definition = response.json()["definition"]
    result = client.post("/component-definitions/sac/plan", json=dict(definition=definition, state_dim=2, action_dim=1))
    assert result.status_code == 200 and result.json()["valid"], result.text
    assert result.json()["plan"]["optimizer_parameter_count"] == 3653
    assert result.json()["production_training_supported"] is True and not result.json()["persisted"]
    raw = dict(graph_id="sac", name="SAC", training_mode="staged", output_node="agent", edges=[], nodes=[
        dict(node_id="agent", component="SACAgent", kind="neural_network", trainable=True,
             input_ports=["environment"], output_ports=["policy"], parameters={})])
    graph = ModelGraph.from_dict(raw)
    assert GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph)).shape.value == "sac_simulation_v1"
    from dsnnml.domain.delivery import delivery_capability_for_profile
    from dsnnml.domain.initialization import initialization_policies
    from dsnnml.domain.recovery_capabilities import recovery_capabilities
    from dsnnml.fmu import packaging

    monkeypatch.setattr(packaging, "available", lambda: True)
    preset = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    assert "fmu" in delivery_capability_for_profile(preset).downloadable_formats
    raw["nodes"][0]["parameters"]["component_definition"] = definition
    custom_graph = ModelGraph.from_dict(raw)
    custom = GraphExecutionProfile.compile(custom_graph, ExecutionPlanner.build(custom_graph))
    assert delivery_capability_for_profile(custom).downloadable_formats == ("onnx",)
    assert initialization_policies(custom) == ["runtime_policy", "fresh"]
    assert initialization_policies(preset) == ["runtime_policy", "fresh"]
    recovery = recovery_capabilities(custom)["nodes"][0]
    assert recovery["internal_progress_status"] == "conditional"
    assert recovery["granularities"] == ["completed_episode"]
    response = client.post("/model-graphs/validate", json={"graph": raw})
    assert response.status_code == 200 and response.json()["valid"], response.text
    assert response.json()["production_ready"] is True
    raw["nodes"][0]["parameters"]["hidden"] = 32
    rejected = client.post("/production-orders", json=dict(name="no dispatch", recipe_snapshot=raw, data_bindings={}))
    assert rejected.status_code == 422, rejected.text


@pytest.mark.parametrize("change", [{"state_dim": True}, {"action_dim": "2"}, {"state_dim": 17},
                                    {"action_dim": 0}, {"train": True}])
def test_strict_request(client, change):
    response = client.post("/component-definitions/sac/plan", json={**dict(definition=draft(), state_dim=2, action_dim=1), **change})
    assert response.status_code == 422


def test_missing_or_bad_digest_and_openapi(client):
    result = client.post("/component-definitions/sac/plan", json=dict(definition=draft(), state_dim=2, action_dim=1))
    assert result.status_code == 200 and not result.json()["valid"]
    assert result.json()["error_items"][0]["code"] == "COMPONENT_DEFINITION_INVALID"
    assert result.json()["production_training_supported"] is True
    spec = client.get("/openapi.json").json()["components"]["schemas"]
    for name in ("SacArchitecturePlanRequest", "SacArchitecturePlanResult"):
        assert all(field.get("description") for field in spec[name]["properties"].values())
