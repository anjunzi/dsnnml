"""Authorized tiny CPU checks; temp-only jobs, no GPU, network or deployment."""

import copy
import hashlib
import json
import os
from pathlib import Path

import numpy as np
import onnxruntime as ort
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cnn_architecture import cnn_parameter_count, validate_cnn_definition
from dsnnml.models.cnn_designed import build_cnn_model
from dsnnml.service.app import create_app
from dsnnml.service.cnn_execution import execute_cnn_field
from dsnnml.service.cnn_incremental import validate_parent_snapshot
from tests.domain.test_cnn_architecture import definition, draft
from tests.service.test_cnn_api import _dataset, _request, _wait
from tests.service.test_cnn_resume import _context, _data, _interrupted, _reject_without_updates, _same_training, _store


def apply_definition(parameters, value=None):
    parameters.pop("channels", None)
    parameters.pop("kernel_size", None)
    parameters["component_definition"] = value or definition()
    return parameters


@pytest.fixture(autouse=True)
def cpu_only(monkeypatch):
    def forbidden(*args, **kwargs):
        raise AssertionError("CNN design acceptance must not probe CUDA")
    # PyTorch Adam itself asks is_available even for CPU tensors. Answer locally
    # instead of querying the driver; forbid actual device enumeration.
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    monkeypatch.setattr(torch.cuda, "device_count", forbidden)


@pytest.mark.parametrize("pool", ["avg", "max"])
@pytest.mark.parametrize("hidden", [[], [5], [5, 3]])
def test_construct_count_and_physical_onnx_parity(tmp_path, pool, hidden):
    raw = draft()
    raw["architecture"]["global_pool"] = pool
    raw["architecture"]["head"]["hidden_dims"] = hidden
    if not hidden:
        raw["architecture"]["head"]["dropout"] = 0
    sealed = validate_cnn_definition(raw, require_digest=False)
    data = _data(tmp_path / "data.npz")
    context = _context(tmp_path / "train", data, parameters={"epochs": 1})
    apply_definition(context.payload["parameters"], sealed)
    result = execute_cnn_field(context)
    payload = torch.load(result.artifacts["checkpoint"], map_location="cpu", weights_only=True)
    model = build_cnn_model(payload["parameters"]).eval()
    model.load_state_dict(payload["state_dict"], strict=True)
    assert sum(p.numel() for p in model.parameters()) == cnn_parameter_count(sealed, 2, 2)
    assert payload["config"]["component_definition"] == sealed
    assert json.loads(Path(result.artifacts["base_card"]).read_text(encoding="utf-8"))["extra"]["component_definition"] == sealed
    with np.load(data) as arrays:
        grids = arrays["test_grids"].copy()
    session = ort.InferenceSession(result.artifacts["model"], providers=["CPUExecutionProvider"])
    for count in (1, 3, 5):
        with torch.no_grad():
            x = (torch.from_numpy(grids[:count]) - payload["input_mean"][None, :, None, None]) / payload["input_scale"][None, :, None, None]
            expected = model(x) * payload["output_scale"] + payload["output_mean"]
        actual = session.run(None, {"grids": grids[:count].reshape(count, -1)})[0]
        np.testing.assert_allclose(actual, expected.numpy(), rtol=1e-4, atol=1e-5)
    # Same tensor shapes but different activation semantics must not inherit.
    changed = copy.deepcopy(sealed)
    changed.pop("definition_sha256")
    changed["architecture"]["blocks"][0]["activation"] = "tanh"
    parameters = copy.deepcopy(payload["parameters"])
    parameters["component_definition"] = validate_cnn_definition(changed, require_digest=False)
    with pytest.raises(ValueError, match="architecture or physical axis mismatch"):
        validate_parent_snapshot(payload, parameters, model.state_dict(), "f" * 64)


@pytest.mark.parametrize("batch", [False, True])
def test_dropout_bn_resume_matches_uninterrupted_cpu(tmp_path, batch):
    data = _data(tmp_path / "data.npz")

    def context(name, source=""):
        result = _context(tmp_path / name, data, source=source, parameters={"epochs": 2, "checkpoint_interval_batches": int(batch)})
        apply_definition(result.payload["parameters"])
        return result

    expected = execute_cnn_field(context("baseline"))
    source = context("source")
    _interrupted(source, point="cnn_batch_checkpoint_complete" if batch else "cnn_epoch_complete", occurrence=1)
    result = execute_cnn_field(context("target", source="source"))
    assert result.outputs["summary"]["resume_status"] == "restored"
    assert result.outputs["summary"]["resume_source_job_id"] == "source"
    _same_training(expected, result)


def test_definition_api_and_graph_fail_closed_without_jobs(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/component-definitions/validate", json={"definition": draft()})
        assert response.status_code == 200 and response.json()["valid"], response.text
        assert response.json()["persisted"] is False
        sealed = response.json()["definition"]
        assert sealed == definition()
        catalog = client.get("/capabilities/component-designs").json()
        assert catalog["definitions"][0]["contract"] == "cnn-sequential-v1"
        recipe = _request(tmp_path / "unused.npz")["recipe_snapshot"]
        apply_definition(recipe["nodes"][0]["parameters"], sealed)
        report = client.post("/model-graphs/validate", json={"graph": recipe}).json()
        assert report["valid"] and report["production_ready"], report
        recipe["nodes"][0]["parameters"]["incremental"] = {
            "parent_job_id": "parent", "checkpoint_sha256": "a" * 64, "model_sha256": "b" * 64, "reason": "test",
        }
        report = client.post("/model-graphs/validate", json={"graph": recipe}).json()
        assert report["training_capabilities"]["recovery"]["nodes"][0]["internal_progress_status"] == "conditional"
        recipe["nodes"][0]["parameters"]["component_definition"]["architecture"]["blocks"][0]["activation"] = "tanh"
        report = client.post("/model-graphs/validate", json={"graph": recipe}).json()
        assert not report["production_ready"]
        invalid = client.post("/component-definitions/validate", json={"definition": sealed}).json()
        assert not invalid["valid"] and invalid["definition"] is None
        assert invalid["error_items"][0]["code"] == "COMPONENT_DEFINITION_INVALID"
        assert client.get("/jobs").json()["jobs"] == []


def test_builtin_constructor_weights_and_config_unchanged():
    from dsnnml.models.cnn_field import CNNFieldConfig, CNNFieldEncoder

    parameters = {"input_variables": ["x", "y"], "output_variables": ["z"], "channels": [16, 32], "kernel_size": 3}
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(12)
        original = CNNFieldEncoder(CNNFieldConfig(in_channels=2, n_outputs=1, channels=[16, 32], kernel_size=3))
        torch.random.default_generator.manual_seed(12)
        actual = build_cnn_model(parameters)
    assert type(actual) is CNNFieldEncoder and vars(actual.config) == vars(original.config)
    assert set(actual.state_dict()) == set(original.state_dict())
    assert all(torch.equal(value, actual.state_dict()[name]) for name, value in original.state_dict().items())


@pytest.mark.parametrize("fault", ["missing", "corrupt", "activation", "adam"])
def test_custom_resume_never_falls_back_to_another_run_or_fresh(tmp_path, monkeypatch, fault):
    data = _data(tmp_path / "data.npz")

    def context(name, source=""):
        result = _context(tmp_path / name, data, source=source, parameters={"epochs": 2})
        apply_definition(result.payload["parameters"])
        return result

    source = context("source")
    payload = _interrupted(source, point="cnn_epoch_complete", occurrence=1)
    # A matching alternative exists, but explicit corrupt/missing source wins.
    unrelated = context("unrelated")
    _interrupted(unrelated, point="cnn_epoch_complete", occurrence=1)
    def unrelated_files():
        directory = unrelated.runtime.local_workspace()
        return {str(path.relative_to(directory)): hashlib.sha256(path.read_bytes()).hexdigest()
                for path in directory.rglob("*") if path.is_file()}
    alternative_before = unrelated_files()
    if fault == "missing":
        _store(source).clear()
    elif fault == "corrupt":
        _store(source).manifest_path.write_text("{}", encoding="utf-8")
    else:
        if fault == "activation":
            payload["parameters"]["component_definition"]["architecture"]["blocks"][0]["activation"] = "tanh"
        else:
            next(iter(payload["optimizer_state_dict"]["state"].values()))["step"].add_(1)
        _store(source).save(payload, completed_epoch=1)
    # Strict retry is shared by builtin and custom CNNs. Assert checkpoint
    # rejection and zero optimizer updates, not an obsolete message prefix.
    _reject_without_updates(context("retry", source="source"), monkeypatch)
    assert unrelated_files() == alternative_before
    assert not (tmp_path / "retry/card.json").exists()


def test_public_new_component_candidate_assessment_and_retrain(tmp_path):
    path = tmp_path / "parent.npz"
    arrays = _dataset(path)
    arrays["train_targets"] = arrays["train_targets"] + 0.1
    arrays["test_targets"] = arrays["test_targets"] + 0.2
    new_path = tmp_path / "new.npz"
    np.savez(new_path, **arrays)
    request = _request(path)
    params = apply_definition(request["recipe_snapshot"]["nodes"][0]["parameters"])
    params["epochs"] = 1

    def ref(data):
        return ArtifactRef.from_local_file(data.stem, data, format="npz", kind="dataset", metadata={
            "contract_id": "grid-supervised-v1", "dataset_version": data.stem,
            "input_variables": params["input_variables"], "output_variables": params["output_variables"],
        }).to_dict()

    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post("/production-orders", json=request)
        assert response.status_code == 202, response.text
        parent = response.json()["job_id"]
        status = _wait(client, parent)
        assert status["status"] == "succeeded", status
        checkpoint = jobs / parent / "cnn/cnn_field.pt"
        before = hashlib.sha256(checkpoint.read_bytes()).hexdigest()
        body = {"artifact": ref(new_path), "reason": "最小 CPU 新架构候选验收", "epochs": 1, "batch_size": 4,
                "assessment": {"retention_data": ref(path), "adaptation_data": ref(new_path)}}
        preview = client.post(f"/jobs/{parent}/candidates/validate", json=body)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        response = client.post(f"/jobs/{parent}/candidates", json=body)
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        status = _wait(client, child)
        assert status["status"] == "succeeded", status
        assert status["summary"]["candidate_assessment"]["status"] == "review_required"
        assert status["summary"]["incremental"]["auto_publish"] is False
        assert client.get(f"/jobs/{child}/model").status_code == 200
        assert hashlib.sha256(checkpoint.read_bytes()).hexdigest() == before
        # Service/model cards must retain the independently saved component identity.
        card = client.get(f"/jobs/{child}/card").json()
        assert card["extra"]["component_definition"] == definition()
        response = client.post(f"/jobs/{child}/retrain", json={"idempotency_key": "custom-cnn-retrain"})
        assert response.status_code == 202, response.text
        status = _wait(client, response.json()["job_id"])
        assert status["status"] == "succeeded", status
        assert status["summary"]["resumed_from_epoch"] == 0
        assert client.get(f"/jobs/{parent}/card").json()["extra"]["component_definition"] == definition()


@pytest.mark.parametrize("candidate", [False, True])
@pytest.mark.parametrize("batch", [False, True])
def test_custom_public_retry_after_storage_failure(tmp_path, monkeypatch, candidate, batch):
    from tests.service.test_cnn_resume_api import _inline_runner

    path = tmp_path / "parent.npz"
    arrays = _dataset(path)
    arrays["train_targets"] += 0.1
    np.savez(tmp_path / "new.npz", **arrays)
    request = _request(path)
    params = apply_definition(request["recipe_snapshot"]["nodes"][0]["parameters"])
    params.update(epochs=2, checkpoint_interval_batches=int(batch))
    jobs = tmp_path / "jobs"
    failure = {"enabled": not candidate}
    real_replace = os.replace

    def fail_pointer(source, destination, *args, **kwargs):
        target = Path(destination)
        if failure["enabled"] and target.parent.name == "in_progress" and target.name.endswith("-resume.json"):
            if json.loads(Path(source).read_text(encoding="utf-8"))["completed_epoch"] == 2:
                raise OSError("injected custom CNN checkpoint outage")
        return real_replace(source, destination, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_pointer)
        with TestClient(create_app(jobs_dir=jobs, runner=_inline_runner())) as client:
            response = client.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            if candidate:
                assert _wait(client, source)["status"] == "succeeded"
                parent = source
                parent_file = jobs / parent / "cnn/cnn_field.pt"
                before = hashlib.sha256(parent_file.read_bytes()).hexdigest()
                failure["enabled"] = True
                response = client.post(f"/jobs/{parent}/candidates", json={
                    "artifact": ArtifactRef.from_local_file("new", tmp_path / "new.npz", format="npz", kind="dataset").to_dict(),
                    "reason": "candidate retry CPU acceptance", "epochs": 2, "batch_size": 4,
                })
                assert response.status_code == 202, response.text
                source = response.json()["job_id"]
            status = _wait(client, source)
            assert status["status"] == "failed", status
            assert "checkpoint outage" in status["error"]
            assert client.get(f"/jobs/{source}/checkpoint-validation").json()["status"] == "files_verified"

    # Restart with the actual node-process executor, retaining the same order.
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "cnn-design-retry"})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        status = _wait(client, target)
        assert status["status"] == "succeeded", status
        assert status["summary"]["resumed_from_epoch"] == 1
        assert status["summary"]["resume_source_job_id"] == source
        card = client.get(f"/jobs/{target}/card").json()
        assert card["extra"]["component_definition"] == definition()
        assert client.get(f"/jobs/{target}/model").status_code == 200
        assert client.get(f"/jobs/{source}").json()["status"] == "failed"
        if candidate:
            assert hashlib.sha256(parent_file.read_bytes()).hexdigest() == before
            assert status["summary"]["incremental"]["parent_job_id"] == parent
