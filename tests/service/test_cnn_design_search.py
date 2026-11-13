"""Tiny synthetic CPU HPO: selection, exact recovery and public delivery."""

import copy
import json
from dataclasses import replace
from functools import partial
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.models.cnn_designed import build_cnn_model
from dsnnml.service.app import create_app
from dsnnml.service.cnn_execution import execute_cnn_field
from tests.domain.test_cnn_design_search import alternative, parameters
from tests.service.test_cnn_api import _dataset, _request, _wait
from tests.service.test_cnn_resume import _context, _data, _same_training
from tests.service.test_cnn_search_partial import stop
from tests.service.test_cnn_search_resume import read_state, state_path


def _failed_search_node(context, batch):
    class Fault:
        def raise_if_requested(self, safe_point=""):
            context.cancellation_token.raise_if_requested(safe_point)
            if safe_point == ("cnn_batch_checkpoint_complete" if batch else "cnn_epoch_complete"):
                raise RuntimeError("synthetic custom HPO failure")

    return execute_cnn_field(replace(context, cancellation_token=Fault()))


def _failed_search_registry(component, batch):
    from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry

    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, partial(_failed_search_node, batch=batch)))
    return registry


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", lambda: pytest.fail("must not query CUDA"))


def configure(raw, *, architectures=True, batch=False):
    design = parameters(architectures)
    raw.pop("channels", None)
    raw.pop("kernel_size", None)
    raw.update(component_definition=design["component_definition"], hpo=design["hpo"], epochs=2,
               checkpoint_interval_batches=int(batch))
    return raw


def context(root, data, source="", *, architectures=True, batch=False):
    ctx = _context(root, data, source=source)
    configure(ctx.payload["parameters"], architectures=architectures, batch=batch)
    return ctx


@pytest.mark.parametrize("architectures", [False, True])
def test_only_validation_selects_and_only_selected_custom_model_exports(tmp_path, monkeypatch, architectures):
    data = _data(tmp_path / "data.npz")
    exports = []
    real_export = torch.onnx.export

    def export(*args, **kwargs):
        exports.append(True)
        return real_export(*args, **kwargs)

    monkeypatch.setattr(torch.onnx, "export", export)
    result = execute_cnn_field(context(tmp_path / "base", data, architectures=architectures))
    assert len(exports) == 1
    report = result.outputs["summary"]["hpo"]
    best = min(report["trials"], key=lambda row: row["best_val_loss"])
    assert best["trial"] == report["selected_trial"] and not report["test_used_for_selection"]
    payload = torch.load(result.artifacts["checkpoint"], weights_only=True)
    card = json.loads(Path(result.artifacts["base_card"]).read_text(encoding="utf-8"))
    assert card["extra"]["component_definition"] == best["parameters"]["component_definition"]
    assert payload["parameters"]["component_definition"] == card["extra"]["component_definition"]
    model = build_cnn_model(payload["parameters"]).eval()
    model.load_state_dict(payload["state_dict"], strict=True)
    with np.load(data) as archive:
        arrays = {key: archive[key] for key in archive.files}
    grids = arrays["test_grids"]
    with torch.no_grad():
        normalized = (torch.from_numpy(grids) - payload["input_mean"][None, :, None, None]) / payload["input_scale"][None, :, None, None]
        expected = model(normalized) * payload["output_scale"] + payload["output_mean"]
    session = ort.InferenceSession(result.artifacts["model"], providers=["CPUExecutionProvider"])
    actual = session.run(None, {"grids": grids.reshape(len(grids), -1)})[0]
    np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-4, atol=1e-5)
    arrays["test_targets"] += 10000
    np.savez_compressed(data, **arrays)
    changed = execute_cnn_field(context(tmp_path / "changed", data, architectures=architectures))
    assert changed.outputs["summary"]["hpo"] == report
    assert changed.metrics != result.metrics


@pytest.mark.parametrize("point,batch,steps", [
    ("cnn_epoch_complete", False, 9), ("cnn_batch_checkpoint_complete", True, 11),
    ("hpo_after_trial", False, 6), ("hpo_before_selected_delivery", True, 0),
])
def test_custom_search_resume_is_exact_and_does_not_repeat_saved_updates(tmp_path, monkeypatch, point, batch, steps):
    data = _data(tmp_path / "data.npz")
    baseline = execute_cnn_field(context(tmp_path / "base", data, batch=batch))
    stop(context(tmp_path / "source", data, batch=batch), point)
    before = state_path(tmp_path / "source").read_bytes()
    calls = []
    real_step = torch.optim.Adam.step

    def step(self, *args, **kwargs):
        calls.append(True)
        return real_step(self, *args, **kwargs)

    monkeypatch.setattr(torch.optim.Adam, "step", step)
    result = execute_cnn_field(context(tmp_path / "target", data, "source", batch=batch))
    assert len(calls) == steps
    assert result.outputs["summary"]["hpo"] == baseline.outputs["summary"]["hpo"]
    assert result.outputs["summary"]["search_budget"]["reserved_epochs"] == (5 if steps in (9, 11) else 4)
    assert state_path(tmp_path / "source").read_bytes() == before
    _same_training(baseline, result)


@pytest.mark.parametrize("fault", ["plan", "implementation", "record", "checkpoint", "budget", "missing"])
def test_changed_custom_search_identity_or_evidence_fails_closed(tmp_path, monkeypatch, fault):
    data = _data(tmp_path / "data.npz")
    stop(context(tmp_path / "source", data, batch=True), "cnn_batch_checkpoint_complete")
    source_path = state_path(tmp_path / "source")
    state = read_state(tmp_path / "source")
    target = context(tmp_path / "target", data, "source", batch=True)
    if fault == "plan":
        target.payload["parameters"]["hpo"]["search_space"]["component_definition"].reverse()
    elif fault == "implementation":
        assert "cnn_designed.py" in state["search_identity"]["implementation"]
        assert "cnn_architecture.py" in state["search_identity"]["implementation"]
        state["search_identity"]["implementation"]["cnn_designed.py"] = "0" * 64
    elif fault == "record":
        state["active_checkpoint"]["parameters"]["component_definition"] = alternative()
        state["active_checkpoint"]["parameters"]["component_definition"]["display_name"] = "tampered"
    elif fault == "checkpoint":
        pointer = state["active_checkpoint"]["checkpoint_pointer"]
        checkpoint = (source_path.parent / pointer["path"]).parent / pointer["manifest"]["checkpoint_file"]
        checkpoint.write_bytes(b"invalid")
    elif fault == "budget":
        state["reserved_epochs"] = 0
    else:
        state["active_checkpoint"] = None
    source_path.write_text(json.dumps(state), encoding="utf-8")
    before = source_path.read_bytes()
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **kw: pytest.fail("invalid search trained"))
    monkeypatch.setattr(torch.onnx, "export", lambda *a, **kw: pytest.fail("invalid search exported"))
    with pytest.raises(ValueError):
        execute_cnn_field(target)
    assert source_path.read_bytes() == before
    assert not (tmp_path / "target/card.json").exists()


def test_public_contract_rejects_bad_unselected_definition_without_admitting_job(tmp_path):
    request = _request(tmp_path / "not-read.npz")
    raw = configure(request["recipe_snapshot"]["nodes"][0]["parameters"])
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        capability = client.get("/capabilities/component-designs").json()["definitions"][0]
        assert capability["hpo_supported"] is True
        graph = client.post("/model-graphs/validate", json={"graph": request["recipe_snapshot"]}).json()
        assert graph["production_ready"], graph
        raw["hpo"]["max_trials"] = 1
        raw["hpo"]["search_space"]["component_definition"][1]["definition_sha256"] = "0" * 64
        invalid = client.post("/production-orders", json=request)
        assert invalid.status_code == 422, invalid.text
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("batch", [False, True])
def test_public_custom_search_failure_restart_retry_and_selected_fresh_retrain(tmp_path, batch):
    from dsnnml.service.node_execution_backend import (
        NodeExecutionBackendRegistry,
        NodeProcessExecutionBackend,
    )
    from dsnnml.service.runner import DefaultJobRunner

    data = tmp_path / "data.npz"
    _dataset(data)
    request = _request(data)
    configure(request["recipe_snapshot"]["nodes"][0]["parameters"], batch=batch)

    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(partial(_failed_search_registry, batch=batch)))
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=DefaultJobRunner(execution_backends=backends))) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        status = _wait(client, source)
        assert status["status"] == "failed" and "synthetic custom HPO failure" in status["error"], status
        assert client.get(f"/jobs/{source}/model").status_code == 409
    before = state_path(jobs / source).read_bytes()
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post(f"/jobs/{source}/retry", json={"reason": "custom HPO CPU acceptance"})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        status = _wait(client, target)
        assert status["status"] == "succeeded", status
        assert status["summary"]["resumed_candidate"]["resumed_from_batch"] == int(batch)
        assert status["summary"]["search_budget"]["reserved_epochs"] == 5
        assert state_path(jobs / source).read_bytes() == before
        assert client.get(f"/jobs/{target}/stages").json()[0]["execution_runtime"]["executor"] == "node_process"
        card = client.get(f"/jobs/{target}/card").json()
        report = status["summary"]["hpo"]
        best = report["trials"][report["selected_trial"] - 1]["parameters"]
        assert card["extra"]["component_definition"] == best["component_definition"]
        assert client.get(f"/jobs/{target}/model").status_code == 200
        # Copy only selected configuration, never weights or the whole search plan.
        recipe = copy.deepcopy(request["recipe_snapshot"])
        recipe["nodes"][0]["parameters"] = best
        response = client.post(f"/jobs/{target}/retrain", json={"recipe_snapshot": recipe})
        assert response.status_code == 202, response.text
        fresh = response.json()["job_id"]
        status = _wait(client, fresh)
        assert status["status"] == "succeeded", status
        assert status["summary"]["resumed_from_epoch"] == 0 and "hpo" not in status["summary"]
        assert client.get(f"/jobs/{fresh}/card").json()["extra"]["component_definition"] == best["component_definition"]
