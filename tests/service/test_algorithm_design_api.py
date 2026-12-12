import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.algorithm_definition import CONTRACTS
from dsnnml.domain.execution import GraphExecutionProfile, ProductionReadinessError
from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph
from dsnnml.service.app import create_app
from tests.domain.test_algorithm_definition import DIMENSIONS, draft
from tests.domain.test_execution import _recipe


@pytest.fixture
def client(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as result:
        yield result


@pytest.mark.parametrize("component", CONTRACTS)
def test_readonly_design_declares_conditional_production(client, component):
    before = client.get("/jobs").json()
    catalog = client.get("/capabilities/component-designs").json()["definitions"]
    item = next(x for x in catalog if x["base_component"] == component)
    assert item["production_training_supported"]
    assert item["execution_parameter"].endswith("component_definition") and item["execution_shapes"]
    response = client.post("/component-definitions/validate", json={"definition": draft(component)})
    assert response.status_code == 200 and response.json()["valid"], response.text
    definition = response.json()["definition"]
    response = client.post("/component-definitions/algorithm/plan", json={"definition": definition, "dimensions": DIMENSIONS[component]})
    assert response.status_code == 200 and response.json()["valid"], response.text
    assert response.json()["production_training_supported"] and not response.json()["persisted"]
    assert client.get("/jobs").json() == before


@pytest.mark.parametrize("component,recipe", [("PODReducer", "reduction_pod.yaml"), ("DMDReducer", "reduction_dmd.yaml"),
    ("KrylovReducer", "reduction_krylov.yaml"), ("BalancedTruncationReducer", "reduction_balanced_truncation.yaml"),
    ("RBFLifter", "reconstruction_rbf.yaml")])
def test_definition_requires_nonconflicting_production_binding(client, component, recipe):
    graph, plan = _recipe(recipe)
    GraphExecutionProfile.compile(graph, plan)  # Preset path remains available.
    raw = graph.to_dict()
    definition = client.post("/component-definitions/validate", json={"definition": draft(component)}).json()["definition"]
    raw["nodes"][0]["parameters"]["component_definition"] = definition
    graph = ModelGraph.from_dict(raw)
    with pytest.raises(ProductionReadinessError, match="repeated"):
        GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
    for key in definition["configuration"]:
        raw["nodes"][0]["parameters"].pop(key, None)
    graph = ModelGraph.from_dict(raw)
    GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))


def test_missing_digest_and_wrong_dimensions_are_structured(client):
    response = client.post("/component-definitions/algorithm/plan", json={"definition": draft("PODReducer"), "dimensions": DIMENSIONS["PODReducer"]})
    assert response.status_code == 200 and not response.json()["valid"]
    assert response.json()["error_items"][0]["code"] == "COMPONENT_DEFINITION_INVALID"
    definition = client.post("/component-definitions/validate", json={"definition": draft("PODReducer")}).json()["definition"]
    response = client.post("/component-definitions/algorithm/plan", json={"definition": definition, "dimensions": {"samples": True, "features": 4}})
    assert not response.json()["valid"]
    assert client.post("/component-definitions/algorithm/plan", json={"definition": definition, "dimensions": {}, "train": True}).status_code == 422


def test_openapi_documents_readonly_status(client):
    schemas = client.get("/openapi.json").json()["components"]["schemas"]
    for name in ("AlgorithmDefinitionPlanRequest", "AlgorithmDefinitionPlanResult"):
        assert all(field.get("description") for field in schemas[name]["properties"].values())


def test_design_never_fits_algorithms(client, monkeypatch):
    from dsnnml.models.reduction.balanced_truncation import BalancedTruncationReducer
    from dsnnml.models.reduction.dmd import DMDReducer
    from dsnnml.models.reduction.krylov import KrylovReducer
    from dsnnml.models.reduction.pod import PODReducer
    from dsnnml.models.reduction.rbf import RBFLifter

    def forbidden(*args, **kwargs):
        raise AssertionError("read-only design must not fit/reduce")

    for model, method in ((PODReducer, "fit"), (DMDReducer, "fit"), (RBFLifter, "fit"),
                          (KrylovReducer, "reduce_with_projection"),
                          (BalancedTruncationReducer, "reduce_with_projection"),
                          (KrylovReducer, "reduce"), (BalancedTruncationReducer, "reduce")):
        monkeypatch.setattr(model, method, forbidden)
    for component in CONTRACTS:
        test_readonly_design_declares_conditional_production(client, component)
