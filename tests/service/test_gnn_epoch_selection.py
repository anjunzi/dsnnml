"""Controlled validation scores test selection, not engineering accuracy."""

import json

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service import gnn_snapshot
from dsnnml.service.app import create_app
from tests.service.test_gnn_designed_chain import request as designed_request
from tests.service.test_gnn_recovery_boundaries import settle
from tests.service.test_gnn_snapshot_api import inline_runner, request


@pytest.mark.parametrize("family", ["preset", "physics", "sage", "gat"])
@pytest.mark.parametrize("improvement,best_epoch", [(5e-10, 1), (2e-9, 2)])
def test_threshold_selection_survives_delivery_retry(tmp_path, monkeypatch, family, improvement, best_epoch):
    value = (designed_request if family in {"sage", "gat"} else request)(
        tmp_path, pinn=family == "physics", aggregator=family if family in {"sage", "gat"} else "sage")
    value["initialization_policy"] = "fresh"
    network = next(n for n in value["recipe_snapshot"]["nodes"] if n["component"] == "GNNTopologyModel")
    network["parameters"]["early_stopping_patience"] = 1
    jobs = tmp_path / "jobs"
    scores = [1., 1. - improvement]
    original = torch.nn.MSELoss.forward

    def controlled(self, prediction, target):
        if not torch.is_grad_enabled() and scores:
            return torch.tensor(scores.pop(0), dtype=torch.float64)
        return original(self, prediction, target)

    def fail(*args, **kwargs):
        raise OSError("test selection delivery failure")

    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        with monkeypatch.context() as patch:
            patch.setattr(torch.nn.MSELoss, "forward", controlled)
            patch.setattr(gnn_snapshot, "save_gnn_snapshot", fail)
            response = client.post("/production-orders", json=value)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = settle(client, source)
        assert failed["status"] == "failed" and "selection delivery failure" in failed["error"]
        assert not scores
        progress = jobs / source / "checkpoints/in_progress"
        manifest = json.loads(next(progress.glob("*-resume.json")).read_text())
        state = torch.load(progress / manifest["checkpoint_file"], weights_only=True)["ordinary_state"]
        assert state["completed_epoch"] == 2 and state["best_epoch"] == best_epoch
        assert state["contract"]["training_parameters"]["patience"] == 1
        if best_epoch == 1:
            assert any(not torch.equal(v, state["model_state_dict"][k]) for k, v in state["best_state_dict"].items())

        adam_step = torch.optim.Adam.step
        reference_steps = []

        def forbidden(self, *args, **kwargs):
            parameters = [p for group in self.param_groups for p in group["params"]]
            assert len(parameters) == 1 and parameters[0].shape == (1,) and parameters[0].grad is None, (
                "terminal epoch recovery must not update model Adam")
            reference_steps.append(True)
            return adam_step(self, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(torch.optim.Adam, "step", forbidden)
            response = client.post(f"/jobs/{source}/retry", json={})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = settle(client, target)
        assert result["status"] == "succeeded", result.get("error")
        assert len(reference_steps) == 2
        actual = torch.load(jobs / target / "gnn/gnn_field.pt", weights_only=True)
        training = torch.load(jobs / target / "checkpoints/network-gnn.pt", weights_only=True)
        assert training["best_epoch"] == best_epoch
        assert all(torch.equal(v, actual["state_dict"][k]) for k, v in state["best_state_dict"].items())
        assert not [e for e in client.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
