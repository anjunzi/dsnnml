"""Owned hard exits at different HPO commit windows; every fit <= 2 CPU epochs."""

import json
import os
from functools import partial
from unittest.mock import patch

import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.cnn_search_journal import SearchJournal
from dsnnml.service.node_execution_backend import (
    NodeExecutionBackendRegistry,
    NodeProcessExecutionBackend,
)
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from tests.domain.test_cnn_design_search import parameters as design_parameters
from tests.service.test_cnn_api import _dataset, _request, _wait

pytestmark = pytest.mark.skipif(os.name != "nt", reason="Windows owned supervision receipt")


def _crash(ctx, point):
    original = SearchJournal.transition
    def transition(self, phase, **updates):
        original(self, phase, **updates)
        active = self.state.get("active_checkpoint")
        manifest = active["checkpoint_pointer"]["manifest"] if active else {}
        if (phase == point or point == "batch" and manifest.get("completed_batches") == 1
                or point == "complete_active" and manifest.get("completed_epoch") == 2):
            os._exit(23)
    with patch.object(SearchJournal, "transition", transition):
        return execute_cnn_field(ctx)


def _registry(function):
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", function))
    return registry


def batch_registry(component):
    return _registry(partial(_crash, point="batch"))


def completed_registry(component):
    return _registry(partial(_crash, point="complete_active"))


def selected_registry(component):
    return _registry(partial(_crash, point="selected_delivery"))


def publishing_registry(component):
    return _registry(partial(_crash, point="publishing"))


def _count_updates(ctx):
    original = torch.optim.Adam.step
    calls = []
    def step(self, *args, **kwargs):
        calls.append(1)
        return original(self, *args, **kwargs)
    with patch.object(torch.optim.Adam, "step", step):
        result = execute_cnn_field(ctx)
    (ctx.runtime.local_workspace() / "test-updates.json").write_text(json.dumps(len(calls)))
    return result


def counting_registry(component):
    return _registry(_count_updates)


def runner(registry):
    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(registry))
    return DefaultJobRunner(execution_backends=backends)


@pytest.mark.parametrize("factory,custom,steps,reserved", [
    (batch_registry, True, 15, 5),
    (completed_registry, False, 0, 2),
    (selected_registry, True, 0, 4),
    (publishing_registry, True, 0, 4),
])
def test_owned_windows_keep_exact_weights_selection_and_update_count(tmp_path, factory, custom, steps, reserved):
    path = tmp_path / "data.npz"
    _dataset(path)
    body = _request(path)
    params = body["recipe_snapshot"]["nodes"][0]["parameters"]
    params["checkpoint_interval_batches"] = 1
    if custom:
        spec = design_parameters()
        params.pop("channels")
        params.pop("kernel_size")
        params.update(component_definition=spec["component_definition"], hpo=spec["hpo"])
    else:
        params["hpo"] = dict(search_space={"lr": [.001]}, max_trials=1, timeout_seconds=120, seed=9)
    app = create_app(jobs_dir=tmp_path / "jobs", runner=runner(factory))
    with TestClient(app) as client:
        manager = app.state.manager
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        assert _wait(client, source)["status"] == "failed"
        source_root = manager._job_dir(source)
        unavailable = client.get(f"/jobs/{source}/model")
        assert unavailable.status_code == 409 and unavailable.json()["error"]["code"] == "JOB_ARTIFACTS_UNAVAILABLE"
        if factory.__name__ == "publication_registry":
            assert (source_root / "onnx/blackbox_step.onnx").is_file()
            assert not (source_root / "cnn/cnn_field.pt").exists()
        before = {str(p): p.read_bytes() for p in source_root.rglob("*") if p.is_file()}
        manager._runner = runner(counting_registry)
        preview = client.post(f"/jobs/{source}/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "checkpoint_numerical_state" in preview.json()["checked"]
        retry = client.post(f"/jobs/{source}/retry", json={})
        assert retry.status_code == 202, retry.text
        target = retry.json()["job_id"]
        done = _wait(client, target)
        assert done["status"] == "succeeded", done
        summary = done["summary"]
        assert summary["search_budget"]["reserved_epochs"] == reserved
        assert json.loads((manager._job_dir(target) / "test-updates.json").read_bytes()) == steps
        assert before == {str(p): p.read_bytes() for p in source_root.rglob("*") if p.is_file()}
        manager._runner = DefaultJobRunner()
        baseline = client.post("/production-orders", json=body)
        assert baseline.status_code == 202, baseline.text
        baseline_id = baseline.json()["job_id"]
        continuous = _wait(client, baseline_id)
        assert continuous["status"] == "succeeded", continuous
        assert summary["hpo"] == continuous["summary"]["hpo"]
        expected = torch.load(manager._job_dir(baseline_id) / "cnn/cnn_field.pt", weights_only=True)
        actual = torch.load(manager._job_dir(target) / "cnn/cnn_field.pt", weights_only=True)
        assert actual["parameters"] == expected["parameters"]
        assert all(torch.equal(v, actual["state_dict"][k]) for k, v in expected["state_dict"].items())
        assert client.get(f"/jobs/{target}/model").status_code == 200
