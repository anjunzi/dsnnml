"""Original HTTP executor's serialized RBF state matches the read-only checker."""

import json
from pathlib import Path

import onnx  # noqa: F401 -- qualified native import order; isort: skip

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.models.reduction.rbf import RBFLifter, RBFLifterConfig
from dsnnml.models.reduction.rbf_validation import verify_fit
from dsnnml.service.app import create_app
from tests.service.test_rbf_execution import _wait

ROOT = Path(__file__).resolve().parents[2]


@pytest.mark.parametrize("c,ridge,reliable", [(None, 1e-6, False), (None, 1e-4, True), (.3, 1e-6, True)])
def test_http_checkpoint_verified_read_only_not_recovery_permission(tmp_path, monkeypatch, c, ridge, reliable):
    sample = ROOT / "sample_data/minimal_rbf_reconstruction"
    request = json.loads((sample / "production_order.local.json").read_text("utf-8"))
    data = sample / "rbf_reconstruction_minimal.npz"
    request["data_bindings"]["lifter.interpolation_data"]["uri"] = data.as_uri()
    request["recipe_snapshot"]["nodes"][0]["parameters"].update(c=c, ridge=ridge)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, max_workers=1)) as client:
        accepted = client.post("/production-orders", json=request)
        assert accepted.status_code == 202, accepted.text
        run_id = accepted.json()["job_id"]
        result = _wait(client, run_id)
        assert result["status"] == "succeeded", result.get("error")
        assert client.get(f"/jobs/{run_id}/model").status_code == 200
        card = client.get(f"/jobs/{run_id}/card").json()
    checkpoint = jobs / run_id / "rbf/rbf_lifter.pt"
    before = {path: path.read_bytes() for path in (checkpoint, data, jobs / run_id / "rbf/report.json")}
    state = torch.load(checkpoint, map_location="cpu", weights_only=True)
    assert state["fit_report"] == card["extra"]["fit_report"]
    model = RBFLifter(RBFLifterConfig(**state["config"]))
    model.load_state_dict(state["state_dict"], strict=True)
    model.c = state["fit_report"]["c"]

    def forbidden(*args, **kwargs):
        raise AssertionError("checking an existing operator must not fit or solve")

    monkeypatch.setattr(RBFLifter, "fit", forbidden)
    monkeypatch.setattr(torch.linalg, "solve", forbidden)
    with np.load(data, allow_pickle=False) as arrays:
        inputs = [torch.from_numpy(arrays[name]) for name in ("source_coords", "target_coords", "fit_samples")]
        arguments = dict(c=c, ridge=state["parameters"]["ridge"], field_variables=state["config"]["field_variables"])
        if reliable:
            checked = verify_fit(model, state["fit_report"], *inputs, **arguments)
            assert checked["fit_state_verified"] is True
            assert checked["recovery_authorized"] is checked["evaluation_verified"] is False
        else:
            # Shipped auto-c/ridge=1e-6 fits successfully but is ill conditioned.
            # Preserve its original data/config; do not weaken strict checking.
            assert state["fit_report"]["condition_number"] * torch.finfo(torch.float32).eps >= 1
            with pytest.raises(ValueError, match="condition"):
                verify_fit(model, state["fit_report"], *inputs, **arguments)
    assert all(path.read_bytes() == value for path, value in before.items())
