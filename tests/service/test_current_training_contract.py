"""The production-order API is the only public training admission contract."""

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactBindingSet
from dsnnml.domain.model_graph import ModelGraph
from dsnnml.service.acceptance import normalize_acceptance_criteria, variable_units_from_bindings
from dsnnml.service.app import create_app
from dsnnml.service.schemas import ProductionOrderSubmit


def request():
    return {
        "name": "current contract",
        "recipe_snapshot": {
            "graph_id": "pod",
            "name": "POD",
            "nodes": [
                {
                    "node_id": "pod",
                    "component": "PODReducer",
                    "kind": "reduction",
                    "input_ports": ["snapshots"],
                }
            ],
            "output_node": "pod",
        },
        "data_bindings": {"pod.snapshots": {"artifact_id": "fixture", "format": "npz"}},
    }


@pytest.mark.parametrize(
    "field,value",
    [
        ("config_path", "unused.yaml"),
        ("config_path", None),
        ("shared_defaults_path", "unused.yaml"),
        ("overrides", {}),
        ("overrides", {"epochs": 2}),
        ("unexpected", True),
    ],
)
def test_removed_fields_are_rejected_without_admission(tmp_path, field, value):
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        response = client.post("/production-orders", json={**request(), field: value})
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
        assert client.get("/jobs").json()["jobs"] == []


def test_old_submit_is_absent_and_openapi_has_one_contract(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        assert client.post("/jobs", json={"config_path": "unused.yaml"}).status_code == 405
        schema = client.get("/openapi.json").json()
        assert "post" not in schema["paths"]["/jobs"]
        assert "JobSubmit" not in schema["components"]["schemas"]
        for name in ("ProductionOrderSubmit", "JobInfo"):
            assert not {"config_path", "shared_defaults_path", "overrides"} & set(
                schema["components"]["schemas"][name]["properties"]
            )
        assert (
            "requires_legacy_config"
            not in schema["components"]["schemas"]["ModelGraphValidationResult"]["properties"]
        )


@pytest.mark.parametrize(
    "options", [{"epochs": 2}, {"onnx_simplify": "false"}, {"export_onnx": False}]
)
def test_delivery_options_cannot_override_training(options):
    with pytest.raises(ValueError):
        ProductionOrderSubmit(**request(), delivery_options=options)


def test_job_reads_never_import_historical_status_files(tmp_path):
    directory = tmp_path / "historical"
    directory.mkdir()
    (directory / "status.json").write_text(
        json.dumps({"job_id": "historical", "status": "failed"}), encoding="utf-8"
    )
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        assert client.get("/jobs/historical").status_code == 404
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("bindings", [
    {"pod.snapshots": "dataset-v1"},
    {"pod.snapshots": {"id": "dataset-v1"}},
    {"pod.snapshots": {"artifact_id": "dataset-v1", "id": "other"}},
    {"training_data": {"artifact_id": "dataset-v1"}},
    {"pod.snapshots": {"artifact_id": "dataset-v1", "typo": True}},
])
def test_old_binding_forms_are_rejected_without_admission(tmp_path, bindings):
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        response = client.post("/production-orders", json={**request(), "data_bindings": bindings})
        assert response.status_code == 422
        assert client.get("/jobs").json()["jobs"] == []
        assert client.get("/production-orders").json()["orders"] == []


@pytest.mark.parametrize("artifact", [
    {"id": "dataset-v1", "uri": "missing.npz"},
    {"artifact_id": "dataset-v1", "id": "other", "uri": "missing.npz"},
])
def test_dataset_preflight_rejects_id_alias(tmp_path, artifact):
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        response = client.post("/datasets/validate", json={
            "contract_id": "field-snapshots-v1", "artifact": artifact,
        })
        assert response.status_code == 422


@pytest.mark.parametrize(
    "path", sorted((Path(__file__).resolve().parents[2] / "sample_data").rglob("production_order*.json")),
    ids=lambda path: path.parent.name + "/" + path.name,
)
def test_shipped_orders_use_current_artifact_contract(path):
    payload = json.loads(path.read_text(encoding="utf-8"))
    graph = ModelGraph.from_dict(payload["recipe_snapshot"])
    bindings = ArtifactBindingSet.from_raw(graph, payload["data_bindings"])
    assert bindings.bindings
    assert all(isinstance(value, dict) for value in bindings.to_dict().values())
    normalize_acceptance_criteria(
        payload.get("acceptance_criteria", []),
        variable_units=variable_units_from_bindings(payload["data_bindings"]),
    )


@pytest.mark.parametrize("criteria", [{}, {"r2": 0.9}, None])
def test_old_acceptance_forms_are_rejected_without_admission(tmp_path, criteria):
    with TestClient(create_app(jobs_dir=tmp_path, runner=lambda ctx: {})) as client:
        response = client.post("/production-orders", json={**request(), "acceptance_criteria": criteria})
        assert response.status_code == 422
        assert response.json()["error"]["code"] == "REQUEST_VALIDATION_FAILED"
        assert client.get("/jobs").json()["jobs"] == []
        schema = client.get("/openapi.json").json()["components"]["schemas"]
        assert schema["ProductionOrderSubmit"]["properties"]["acceptance_criteria"]["type"] == "array"


@pytest.mark.parametrize("changes", [
    {"threshold": True}, {"threshold": "0.9"}, {"required": "false"}, {"extra": 1},
])
def test_acceptance_fields_are_strict(changes):
    criterion = {"criterion_id": "r2-check", "metric": "r2", "operator": "gte",
                 "threshold": 0.9, "scope": "end_to_end", "unit": "1", "required": True}
    with pytest.raises(ValueError):
        ProductionOrderSubmit(**request(), acceptance_criteria=[{**criterion, **changes}])
