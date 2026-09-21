"""The production-order API is the only public training admission contract."""

import json

import pytest
from fastapi.testclient import TestClient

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
