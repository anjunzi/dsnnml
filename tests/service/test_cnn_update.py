"""Tiny synthetic CPU training only; temp files, no GPU, deployment or pressure."""

import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.models.cnn_designed import build_cnn_model
from dsnnml.service.app import create_app
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.training.cnn_update import apply_cnn_update_plan, cnn_training_mode, cnn_update_plan
from tests.domain.test_cnn_update import policy
from tests.service.test_cnn_api import _dataset, _request, _wait
from tests.service.test_cnn_design import apply_definition
from tests.service.test_cnn_resume import _context, _data, _interrupted, _same_training, _store


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    def forbidden(*args, **kwargs):
        raise AssertionError("no CUDA enumeration in CPU acceptance")
    monkeypatch.setattr(torch.cuda, "device_count", forbidden)


def snapshot(result):
    return torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)


def parent_and_candidate(tmp_path, custom, selected, batch=False):
    path = _data(tmp_path / "parent.npz")
    parent = _context(tmp_path / "parent", path, parameters={"epochs": 1})
    if custom:
        apply_definition(parent.payload["parameters"])
    result = execute_cnn_field(parent)
    (tmp_path / "parent/status.json").write_text(json.dumps({"job_id": "parent", "status": "succeeded"}), encoding="utf-8")
    with np.load(path) as source:
        arrays = {name: source[name] for name in source.files}
    arrays["train_targets"] += np.float32(.2)
    new_path = tmp_path / "new.npz"
    np.savez(new_path, **arrays)
    spec = {"parent_job_id": "parent", "checkpoint_sha256": hashlib.sha256(Path(result.artifacts["checkpoint"]).read_bytes()).hexdigest(),
            "model_sha256": hashlib.sha256(Path(result.artifacts["model"]).read_bytes()).hexdigest(), "reason": "tiny CPU acceptance"}
    if selected is not None:
        spec["update_policy"] = selected

    def candidate(name, source=""):
        parameters = copy.deepcopy(parent.payload["parameters"])
        parameters.update(epochs=2, incremental=spec)
        if batch:
            parameters["checkpoint_interval_batches"] = 1
        context = _context(tmp_path / name, new_path, source=source, parameters=parameters)
        if custom:
            apply_definition(context.payload["parameters"], parameters["component_definition"])
        return context
    return result, candidate


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("selected", [policy(), policy("all", "freeze"), policy("all", "update_selected"),
    policy("selected_modules", "update_selected", ["blocks.0"]),
    policy("selected_modules", "freeze", ["blocks.1", "head"])])
def test_training_updates_only_selected_parameters_and_buffers(tmp_path, custom, selected):
    parent, candidate = parent_and_candidate(tmp_path, custom, selected)
    before = Path(parent.artifacts["checkpoint"]).read_bytes()
    result = execute_cnn_field(candidate("child"))
    child, old = snapshot(result), snapshot(parent)
    report = json.loads(Path(result.artifacts["report"]).read_text(encoding="utf-8"))
    plan = report["training"]["incremental"]["update_plan"]
    for name in plan["frozen_parameter_names"] + plan["frozen_buffer_names"]:
        assert torch.equal(child["state_dict"][name], old["state_dict"][name]), name
    assert any(not torch.equal(child["state_dict"][name], old["state_dict"][name]) for name in plan["trainable_parameter_names"])
    for name in plan["updated_buffer_names"]:
        if name.endswith("num_batches_tracked"):
            assert child["state_dict"][name].item() == child["best_epoch"] * 3
    assert before == Path(parent.artifacts["checkpoint"]).read_bytes()
    assert report["evaluation"]["onnx_parity"]["passed"]


def test_bn_affine_can_train_with_frozen_statistics_and_frozen_head_has_no_dropout():
    params = apply_definition({"input_variables": ["x"], "output_variables": ["y"]})
    params["incremental"] = {"update_policy": policy("selected_modules", "freeze", ["blocks.0"])}
    model = build_cnn_model(params)
    plan = cnn_update_plan(model, params)
    apply_cnn_update_plan(model, plan)
    model.eval()
    cnn_training_mode(model, plan)
    assert model.conv[1].weight.requires_grad and not model.conv[1].training
    assert not model.head.training
    assert all(not module.training for module in model.head.modules())
    assert not any(p.requires_grad for p in model.head.parameters())
    before = torch.get_rng_state().clone()
    with torch.device("meta"):
        meta = build_cnn_model(params)
    assert cnn_update_plan(meta, params) == plan
    assert torch.equal(torch.get_rng_state(), before)


def test_contracts_expose_policy_and_graph_rejects_invalid_selection_without_jobs(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        schema = client.get("/capabilities/training-parameters").json()["request_schemas"]["fine_tune"]
        assert "cnn_update_policy" in schema["properties"]
        assert schema["$defs"]["CnnUpdatePolicy"]["additionalProperties"] is False
        for value in schema["$defs"]["CnnUpdatePolicy"]["properties"].values():
            assert value["description"]
        recipe = _request(tmp_path / "unused.npz")["recipe_snapshot"]
        spec = {"parent_job_id": "parent", "checkpoint_sha256": "a" * 64, "model_sha256": "b" * 64,
                "reason": "test", "update_policy": policy()}
        recipe["nodes"][0]["parameters"]["incremental"] = spec
        report = client.post("/model-graphs/validate", json={"graph": recipe}).json()
        assert report["production_ready"], report
        assert report["training_capabilities"]["recovery"]["nodes"][0]["internal_progress_status"] == "conditional"
        spec["update_policy"] = policy("selected_modules", modules=["blocks.99"])
        report = client.post("/model-graphs/validate", json={"graph": recipe}).json()
        assert not report["production_ready"]
        invalid = client.post("/jobs/missing/candidates", json={"artifact": {}, "reason": "test",
            "cnn_update_policy": {**policy(), "unknown": True}})
        assert invalid.status_code == 422
        assert client.get("/jobs").json()["jobs"] == []


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("batch", [False, True])
@pytest.mark.parametrize("selected", [policy(), policy("selected_modules", "update_selected", ["blocks.0", "head"])])
def test_selected_recovery_is_exact_and_optimizer_excludes_frozen_weights(tmp_path, custom, batch, selected):
    parent, candidate = parent_and_candidate(tmp_path, custom, selected, batch)
    expected = execute_cnn_field(candidate("baseline"))
    state = _interrupted(candidate("source"), point="cnn_batch_checkpoint_complete" if batch else "cnn_epoch_complete", occurrence=1)
    plan = expected.outputs["summary"]["incremental"]["update_plan"]
    assert len(state["optimizer_state_dict"]["state"]) == len(plan["trainable_parameter_names"])
    actual = execute_cnn_field(candidate("retry", source="source"))
    _same_training(expected, actual)


@pytest.mark.parametrize("defect", ["frozen_weight", "frozen_buffer", "adam", "policy", "missing"])
def test_invalid_selected_recovery_fails_closed(tmp_path, defect):
    _, candidate = parent_and_candidate(tmp_path, False, policy())
    source = candidate("source")
    payload = _interrupted(source, point="cnn_epoch_complete", occurrence=1)
    if defect == "missing":
        _store(source).clear()
    else:
        if defect == "frozen_weight":
            payload["model_state_dict"]["conv.0.weight"].add_(1)
        elif defect == "frozen_buffer":
            payload["model_state_dict"]["conv.1.running_mean"].add_(1)
        elif defect == "adam":
            next(iter(payload["optimizer_state_dict"]["state"].values()))["step"].add_(1)
        else:
            payload["parameters"]["incremental"]["update_policy"]["batch_norm_statistics"] = "update_selected"
        _store(source).save(payload, completed_epoch=1)
    with pytest.raises(ValueError, match="CNN"):
        execute_cnn_field(candidate("retry", source="source"))
    assert not (tmp_path / "retry/card.json").exists()


@pytest.mark.parametrize("custom", [False, True])
def test_explicit_all_update_matches_existing_default(tmp_path, custom):
    _, candidate = parent_and_candidate(tmp_path, custom, None)
    default = execute_cnn_field(candidate("default"))
    explicit = candidate("explicit")
    explicit.payload["parameters"]["incremental"]["update_policy"] = policy("all", "update_selected")
    result = execute_cnn_field(explicit)
    _same_training(default, result)


@pytest.mark.parametrize("custom", [False, True])
def test_public_preview_submit_retry_and_retrain(tmp_path, monkeypatch, custom):
    from tests.service.test_cnn_resume_api import _inline_runner

    path = tmp_path / "data.npz"
    arrays = _dataset(path)
    arrays["train_targets"] += .1
    np.savez(tmp_path / "new.npz", **arrays)
    request = _request(path)
    parameters = request["recipe_snapshot"]["nodes"][0]["parameters"]
    if custom:
        apply_definition(parameters)
    parameters.update(epochs=2, checkpoint_interval_batches=1)
    jobs = tmp_path / "jobs"
    failure = {"enabled": False}
    replace = os.replace

    def fail_pointer(src, dst, *args, **kwargs):
        if failure["enabled"] and Path(dst).parent.name == "in_progress" and Path(dst).name.endswith("-resume.json"):
            if json.loads(Path(src).read_text(encoding="utf-8"))["completed_epoch"] == 2:
                raise OSError("injected CNN update storage outage")
        return replace(src, dst, *args, **kwargs)

    body = {"artifact": ArtifactRef.from_local_file("new", tmp_path / "new.npz", format="npz", kind="dataset").to_dict(),
            "reason": "selected head CPU acceptance", "epochs": 2, "batch_size": 4, "cnn_update_policy": policy()}
    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_pointer)
        with TestClient(create_app(jobs_dir=jobs, runner=_inline_runner())) as client:
            response = client.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            parent = response.json()["job_id"]
            assert _wait(client, parent)["status"] == "succeeded"
            old = (jobs / parent / "cnn/cnn_field.pt").read_bytes()
            invalid = client.post(f"/jobs/{parent}/candidates", json={**body, "cnn_update_policy": policy("selected_modules", modules=["blocks.99"])})
            assert invalid.status_code == 422 and invalid.json()["error"]["code"] == "CANDIDATE_CONFIGURATION_INVALID", invalid.text
            preview = client.post(f"/jobs/{parent}/candidates/validate", json=body)
            assert preview.status_code == 200 and preview.json()["eligible"], preview.text
            plan = preview.json()["cnn_update_plan"]
            assert plan["selected_modules"] == ["head"] and not plan["updated_buffer_names"]
            assert len(client.get("/jobs").json()["jobs"]) == 1
            failure["enabled"] = True
            response = client.post(f"/jobs/{parent}/candidates", json=body)
            assert response.status_code == 202, response.text
            failed = response.json()["job_id"]
            status = _wait(client, failed)
            assert status["status"] == "failed" and "storage outage" in status["error"], status
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post(f"/jobs/{failed}/retry", json={"idempotency_key": "selected-retry"})
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        status = _wait(client, child)
        assert status["status"] == "succeeded", status
        assert status["summary"]["resumed_from_epoch"] == 1
        assert status["summary"]["incremental"]["update_plan"] == plan
        assert client.get(f"/jobs/{child}/model").status_code == 200
        card = client.get(f"/jobs/{child}/card").json()
        assert card["training"]["incremental"]["update_plan"] == plan
        response = client.post(f"/jobs/{child}/retrain", json={"idempotency_key": "selected-retrain"})
        assert response.status_code == 202, response.text
        fresh = response.json()["job_id"]
        status = _wait(client, fresh)
        assert status["status"] == "succeeded", status
        assert "incremental" not in json.loads((jobs / fresh / "cnn/report.json").read_text(encoding="utf-8"))["parameters"]
        assert old == (jobs / parent / "cnn/cnn_field.pt").read_bytes()
