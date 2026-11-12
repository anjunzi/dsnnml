from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import onnx
import yaml
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app

_ROOT = Path(__file__).resolve().parents[2]


def _field(samples: np.ndarray, coords: np.ndarray) -> np.ndarray:
    x = coords[:, 0][None, :]
    y = coords[:, 1][None, :]
    phase = samples[:, None]
    return (
        np.sin(np.pi * (x + 0.15 * phase))
        + 0.5 * np.cos(np.pi * (y - 0.1 * phase))
    ).astype(np.float32)


def _dataset(path: Path) -> None:
    source_axis = np.linspace(0.0, 1.0, 3, dtype=np.float32)
    target_axis = np.linspace(0.0, 1.0, 5, dtype=np.float32)
    source = np.asarray(
        [(x, y) for y in source_axis for x in source_axis], dtype=np.float32
    )
    target = np.asarray(
        [(x, y) for y in target_axis for x in target_axis], dtype=np.float32
    )
    fit_phase = np.linspace(0.0, 1.0, 6, dtype=np.float32)
    validation_phase = np.asarray([0.12, 0.37, 0.82], dtype=np.float32)
    np.savez_compressed(
        path,
        source_coords=source,
        target_coords=target,
        fit_samples=_field(fit_phase, source),
        validation_source_values=_field(validation_phase, source),
        validation_target_values=_field(validation_phase, target),
    )


def _wait(client: TestClient, job_id: str) -> dict:
    deadline = time.monotonic() + 60
    while time.monotonic() < deadline:
        info = client.get(f"/jobs/{job_id}").json()
        if info["status"] in {"succeeded", "failed", "canceled"}:
            return info
        time.sleep(0.05)
    raise TimeoutError(job_id)


def test_standalone_rbf_runs_through_production_api(tmp_path):
    dataset = tmp_path / "rbf.npz"
    _dataset(dataset)
    recipe = yaml.safe_load(
        (_ROOT / "configs" / "recipes" / "reconstruction_rbf.yaml").read_text(
            encoding="utf-8"
        )
    )
    request = {
        "name": "RBF production test",
        "recipe_snapshot": recipe,
        "data_bindings": {
            "lifter.interpolation_data": {
                "artifact_id": "rbf-test-v1",
                "uri": dataset.as_uri(),
                "kind": "dataset",
                "format": "npz",
            }
        },
        "requested_delivery_format": "onnx",
        "acceptance_criteria": [{"criterion_id": "relative_l2", "metric": "relative_l2", "operator": "lte", "threshold": 0.25, "scope": "end_to_end", "unit": "1", "required": True}],
        "device": "cpu",
    }
    app = create_app(jobs_dir=tmp_path / "jobs", max_workers=1)
    with TestClient(app) as client:
        validation = client.post(
            "/model-graphs/validate", json={"graph": recipe}
        )
        assert validation.status_code == 200
        assert validation.json()["execution_shape"] == "reconstruction"
        assert validation.json()["production_ready"] is True

        response = client.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        reference = response.json()
        assert reference["delivery_capability"]["downloadable_formats"] == ["onnx"]
        info = _wait(client, reference["job_id"])
        assert info["status"] == "succeeded", info.get("error")
        assert info["summary"]["execution_shape"] == "reconstruction"
        assert info["summary"]["component"] == "RBFLifter"
        assert info["summary"]["delivery_type"] == "spatial_reconstruction_operator"
        assert info["summary"]["relative_l2"] < 0.25
        assert info["summary"]["delivery_capability"]["available_formats"] == ["onnx"]

        stages = client.get(f"/jobs/{reference['job_id']}/stages").json()
        assert len(stages) == 1
        assert stages[0]["component"] == "RBFLifter"
        assert stages[0]["execution_runtime"]["executor"] == "node_process"
        assert stages[0]["output_artifacts"]["dense_field"]["format"] == "onnx"

        card = client.get(f"/jobs/{reference['job_id']}/card").json()
        assert card["architecture"] == "RBFLifter"
        assert card["evaluation"]["metric_validity"]["per_variable"]
        assert card["evaluation"]["metric_contract"] == "regression-evaluation-v2"
        assert "rmse" not in card["evaluation"]["summary"]
        assert card["evaluation"]["per_variable"]
        assert card["model_contract"]["execution_shape"] == "reconstruction"
        assert card["extra"]["source_points"] == 9
        assert card["extra"]["target_points"] == 25

        model = client.get(f"/jobs/{reference['job_id']}/model")
        assert model.status_code == 200
        assert "_rbf_lifter.onnx" in model.headers["content-disposition"]
        loaded = onnx.load_from_string(model.content)
        onnx.checker.check_model(loaded)
        assert loaded.graph.input[0].name == "source_values"
        assert loaded.graph.output[0].name == "dense_values"


def test_standalone_rbf_rejects_incomplete_npz(tmp_path):
    dataset = tmp_path / "bad-rbf.npz"
    np.savez_compressed(dataset, source_coords=np.zeros((2, 2), dtype=np.float32))
    recipe = yaml.safe_load(
        (_ROOT / "configs" / "recipes" / "reconstruction_rbf.yaml").read_text(
            encoding="utf-8"
        )
    )
    request = {
        "name": "Invalid RBF production test",
        "recipe_snapshot": recipe,
        "data_bindings": {
            "lifter.interpolation_data": {
                "artifact_id": "bad-rbf",
                "uri": dataset.as_uri(),
                "format": "npz",
            }
        },
        "device": "cpu",
    }
    app = create_app(jobs_dir=tmp_path / "jobs", max_workers=1)
    with TestClient(app) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 202
        info = _wait(client, response.json()["job_id"])
        assert info["status"] == "failed"
        assert "missing arrays" in json.dumps(info["error"])
