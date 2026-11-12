"""Public preflight contract only; does not submit training jobs."""

import json
from pathlib import Path

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.dataset_validation import validate_dataset_artifact
from tests.service.test_anomaly_dataset_validation import _arrays, _save


@pytest.mark.parametrize("kind", ["missing", "valid", "nan", "shape", "one_sample"])
def test_search_preflight_requires_independent_validation_shape(tmp_path, kind):
    arrays = _arrays()
    if kind != "missing":
        arrays["validation_windows"] = np.zeros((2, 8, 3))
    if kind == "nan":
        arrays["validation_windows"][0, 0, 0] = np.nan
    if kind == "shape":
        arrays["validation_windows"] = np.zeros((2, 7, 3))
    if kind == "one_sample":
        arrays["validation_windows"] = np.zeros((1, 8, 3))
    path = _save(tmp_path, arrays)
    artifact = {"artifact_id": "search", "uri": str(path), "format": "npz"}
    before = path.read_bytes()
    result = validate_dataset_artifact("window-anomaly-search-v1", artifact,
                                      {"seq_len": 8, "sensor_variables": ["a", "b", "c"]})
    assert result.valid is (kind == "valid")
    if kind == "valid":
        assert result.observed["split_windows"]["validation"] == 2
        assert result.observed["members"]["validation_windows"]["shape"] == [2, 8, 3]
    assert validate_dataset_artifact("window-anomaly-v1", artifact).valid
    assert path.read_bytes() == before


def test_search_contract_http_and_machine_catalog(tmp_path):
    arrays = _arrays()
    arrays["validation_windows"] = np.zeros((2, 8, 3))
    path = _save(tmp_path, arrays)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/datasets/validate", json={"contract_id": "window-anomaly-search-v1",
            "artifact": {"artifact_id": "search", "uri": str(path), "format": "npz"}})
        assert response.status_code == 200, response.text
        assert response.json()["valid"]
        assert client.get("/jobs").json()["jobs"] == []
        catalog = client.get("/capabilities/dataset-contracts").json()
        assert any(item["contract_id"] == "window-anomaly-search-v1" for item in catalog["contracts"])
    raw = json.loads((Path(__file__).parents[2] / "contracts/dataset-contracts.json").read_text(encoding="utf-8"))
    contract = next(item for item in raw["contracts"] if item["contract_id"] == "window-anomaly-search-v1")
    assert "validation_windows" in contract["required_members"]


def test_search_contract_cannot_enter_ordinary_training(tmp_path):
    from dataclasses import replace

    from dsnnml.service.anomaly_execution import execute_transformer_anomaly
    from tests.service.test_anomaly_execution import _context

    context = _context(tmp_path / "ordinary")
    ref = context.inputs["training_data"]
    context = replace(context, inputs={"training_data": replace(ref,
        metadata={**ref.metadata, "contract_id": "window-anomaly-search-v1"})})
    with pytest.raises(ValueError, match="contract_id"):
        execute_transformer_anomaly(context)
    assert not (context.runtime.local_workspace() / "onnx").exists()


@pytest.mark.parametrize("valid", [True, False])
def test_preflight_uses_actual_pure_search_plan(tmp_path, valid):
    from tests.service.test_anomaly_search_plan import context
    arrays = _arrays()
    arrays["validation_windows"] = np.zeros((2, 8, 3))
    path = _save(tmp_path, arrays)
    parameters = context().parameters
    parameters.update(seq_len=8, sensor_variables=["a", "b", "c"])
    if not valid:
        parameters["hpo"]["search_space"] = {"n_heads": [3, 2]}
    result = validate_dataset_artifact("window-anomaly-search-v1",
        {"artifact_id": "search", "uri": str(path), "format": "npz"}, parameters)
    assert result.valid is valid
    if valid:
        assert result.observed["search_plan"]["candidate_count"] == 2
        assert result.observed["search_plan"]["reserved_epochs"] == 4
    else:
        assert result.findings[0].category == "training_fit"
        assert result.findings[0].code == "DATASET_VALIDATION_PARAMETER_INVALID"
