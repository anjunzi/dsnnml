"""Public RBF production must expose corrected selection, not a clipped score."""

import numpy as np
import pytest
import torch
import yaml
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.models.test_rbf_loocv import _leave_one_out_rmse
from tests.service.test_rbf_execution import _ROOT, _wait


@pytest.mark.parametrize("shape_parameter", [None, .3])
def test_rbf_http_card_reports_real_loocv_or_explicit_not_computed(tmp_path, shape_parameter):
    source = np.array([[0.], [.2], [.6], [1.]], dtype=np.float32)
    target = np.linspace(0, 1, 5, dtype=np.float32).reshape(-1, 1)
    fit = np.stack((source[:, 0], source[:, 0] ** 2))
    path = tmp_path / "smooth-rbf.npz"
    np.savez(path, source_coords=source, target_coords=target, fit_samples=fit,
             validation_source_values=.5 * fit,
             validation_target_values=.5 * np.stack((target[:, 0], target[:, 0] ** 2)))
    before = path.read_bytes()
    recipe = yaml.safe_load((_ROOT / "configs/recipes/reconstruction_rbf.yaml").read_text(encoding="utf-8"))
    recipe["nodes"][0]["parameters"]["c"] = shape_parameter
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", max_workers=1)) as client:
        accepted = client.post("/production-orders", json={
            "name": "RBF LOOCV regression", "recipe_snapshot": recipe, "device": "cpu",
            "requested_delivery_format": "onnx",
            "data_bindings": {"lifter.interpolation_data": {
                "artifact_id": "smooth-rbf", "kind": "dataset", "format": "npz", "uri": path.as_uri()}}})
        assert accepted.status_code == 202, accepted.text
        run_id = accepted.json()["job_id"]
        result = _wait(client, run_id)
        assert result["status"] == "succeeded", result.get("error")
        card_response = client.get("/jobs/" + run_id + "/card")
        assert card_response.status_code == 200
        report = card_response.json()["extra"]["fit_report"]
        if shape_parameter is None:
            coords = torch.from_numpy(source)
            distances = torch.cdist(coords, coords)
            mean_nearest = float((distances + torch.eye(4) * distances.max()).min(1).values.mean())
            candidates = mean_nearest * torch.logspace(-1, 1, 12)
            errors = [_leave_one_out_rmse((distances.square() + float(c) ** 2).sqrt(),
                                         torch.from_numpy(fit), 1e-6) for c in candidates]
            winner = min(range(len(errors)), key=errors.__getitem__)
            assert report["c"] == pytest.approx(float(candidates[winner]))
            # This tiny high-c matrix is ill conditioned in float32. The oracle
            # uses separate solves; do not demand bitwise inverse equivalence.
            assert report["loocv_error"] == pytest.approx(errors[winner], rel=.02, abs=1e-5)
            assert result["summary"]["loocv_error"] == report["loocv_error"]
        else:
            assert report["c"] == shape_parameter
            assert report["loocv_error"] is None
            assert result["summary"]["loocv_error"] is None
        assert client.get("/jobs/" + run_id + "/model").status_code == 200
    assert path.read_bytes() == before
