"""Configuration lineage and weight inheritance are separate public workflows."""

import copy
import hashlib
import json
import os
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.retraining import build_retraining_request
from dsnnml.service.schemas import RetrainRequest
from tests.service.test_cnn_api import _dataset, _request, _wait
from tests.service.test_cnn_resume_api import _inline_runner, _run_start, _submit


@pytest.fixture
def source_client(tmp_path):
    path = tmp_path / "source.npz"
    _dataset(path)
    app = create_app(jobs_dir=tmp_path / "jobs", runner=lambda ctx: {})
    with TestClient(app) as client:
        request = _request(path)
        request.update(created_by="original-author", delivery_options={"onnx_simplify": False, "fmu_readiness_check": False})
        source = _submit(client, request)
        assert _wait(client, source)["status"] == "succeeded"
        yield client, app.state.manager, source


def test_copy_uses_new_order_and_configuration_only_lineage_without_model_files(source_client):
    client, manager, source = source_client
    assert not manager.model_path(source).exists()
    original = manager.require_order_snapshot(source)
    before = copy.deepcopy(original)
    response = client.post(f"/jobs/{source}/retrain", json={"idempotency_key": "retrain-key"})
    assert response.status_code == 202, response.text
    reference = response.json()
    target = reference["job_id"]
    assert target != source and reference["order_id"] != original["order_id"]
    order = manager.require_order_snapshot(target)
    assert order["recipe_snapshot"] == original["recipe_snapshot"]
    assert order["data_bindings"] == original["data_bindings"]
    assert order["delivery_options"] == original["delivery_options"]
    assert order["created_by"] == ""
    assert order["initialization_policy"] == "fresh"
    provenance = order["configuration_source"]
    assert provenance["kind"] == "configuration_only"
    assert provenance["job_id"] == source
    assert provenance["order_id"] == original["order_id"]
    assert provenance["removed_parent_settings"] == []
    assert len(provenance["order_sha256"]) == 64
    info = client.get(f"/jobs/{target}").json()
    assert info["source_job_id"] == ""
    assert info["root_job_id"] == target and info["attempt"] == 1
    replay = client.post(f"/jobs/{source}/retrain", json={"idempotency_key": "retrain-key"})
    assert replay.status_code == 202
    assert replay.json()["job_id"] == target and replay.json()["idempotent_replay"]
    conflict = client.post(f"/jobs/{source}/retrain", json={"idempotency_key": "retrain-key", "name": "changed"})
    assert conflict.status_code == 409
    assert manager.require_order_snapshot(source) == before


@pytest.mark.parametrize("field", ["name", "recipe_snapshot", "data_bindings", "device", "delivery_options", "acceptance_criteria"])
def test_explicit_null_is_not_silent_inheritance(source_client, field):
    client, _, source = source_client
    before = client.get("/jobs").json()
    response = client.post(f"/jobs/{source}/retrain", json={field: None})
    assert response.status_code == 422
    assert client.get("/jobs").json() == before
    schema = client.get("/openapi.json").json()["components"]["schemas"]["RetrainRequest"]
    assert field not in schema.get("required", [])
    assert "default" not in schema["properties"][field]
    assert {"type": "null"} not in schema["properties"][field].get("anyOf", [])


def test_replacement_objects_and_explicit_nullable_delivery(source_client):
    client, manager, source = source_client
    recipe = copy.deepcopy(manager.require_order_snapshot(source)["recipe_snapshot"])
    recipe["nodes"][0]["parameters"]["epochs"] = 5
    response = client.post(f"/jobs/{source}/retrain", json={
        "recipe_snapshot": recipe, "acceptance_criteria": [], "requested_delivery_format": None,
        "delivery_options": {"onnx_simplify": True}, "created_by": "new-author",
    })
    assert response.status_code == 202, response.text
    order = manager.require_order_snapshot(response.json()["job_id"])
    assert order["recipe_snapshot"] == recipe
    assert order["requested_delivery_format"] is None
    assert order["acceptance_criteria"] == []
    assert order["created_by"] == "new-author"
    assert order["delivery_options"] == {"onnx_simplify": True, "fmu_readiness_check": True}
    # Empty replacement is not silently merged with the source's valid graph.
    invalid = client.post(f"/jobs/{source}/retrain", json={"recipe_snapshot": {}})
    assert invalid.status_code == 422


def test_missing_database_source_does_not_fall_back_to_local_order(source_client, monkeypatch):
    client, manager, source = source_client
    assert manager.order_path(source).is_file()
    monkeypatch.setattr(manager._orders, "get", lambda _: None)
    response = client.post(f"/jobs/{source}/retrain", json={})
    assert response.status_code == 400
    assert response.json()["error"]["code"] == "RETRAIN_SNAPSHOT_UNAVAILABLE"
    assert client.post("/jobs/missing/retrain", json={}).status_code == 404


def test_concurrent_requests_reserve_one_new_order(source_client):
    client, _, source = source_client
    def submit(_):
        return client.post(f"/jobs/{source}/retrain", json={"idempotency_key": "concurrent-retrain"})
    with ThreadPoolExecutor(max_workers=4) as pool:
        responses = list(pool.map(submit, range(4)))
    assert all(response.status_code == 202 for response in responses)
    assert len({response.json()["job_id"] for response in responses}) == 1
    assert sum(not response.json()["idempotent_replay"] for response in responses) == 1


@pytest.mark.parametrize("status", ["pending", "running", "canceling", "canceled", "failed", "succeeded"])
def test_configuration_copy_does_not_depend_on_source_execution_state(source_client, monkeypatch, status):
    client, manager, source = source_client
    original = manager.get
    info = {**original(source), "status": status}
    monkeypatch.setattr(manager, "get", lambda job: info if job == source else original(job))
    response = client.post(f"/jobs/{source}/retrain", json={})
    assert response.status_code == 202, response.text


@pytest.mark.parametrize("body", [{"initialization_policy": "runtime_policy"},
                                  {"configuration_source": {"job_id": "forged"}}, {"overrides": {"epochs": 1}}])
def test_retrain_rejects_unrecognized_or_nonfresh_settings(source_client, body):
    client, _, source = source_client
    assert client.post(f"/jobs/{source}/retrain", json=body).status_code == 422


def test_inherited_cnn_parent_settings_removed_but_explicit_recipe_is_not_rewritten(source_client):
    _, manager, source = source_client
    order = manager.require_order_snapshot(source)
    order["recipe_snapshot"]["nodes"][0]["parameters"]["incremental"] = {
        "parent_job_id": "older", "checkpoint_sha256": "a" * 64, "model_sha256": "b" * 64,
        "reason": "prior candidate", "assessment": {"old": "settings"},
    }
    before = copy.deepcopy(order)
    request, provenance = build_retraining_request(manager.get(source), order, RetrainRequest())
    assert "incremental" not in request.recipe_snapshot["nodes"][0]["parameters"]
    assert provenance["removed_parent_settings"] == [order["recipe_snapshot"]["nodes"][0]["node_id"] + ".incremental"]
    assert order == before
    explicit, provenance = build_retraining_request(manager.get(source), order, RetrainRequest(recipe_snapshot=order["recipe_snapshot"]))
    assert "incremental" in explicit.recipe_snapshot["nodes"][0]["parameters"]
    assert provenance["removed_parent_settings"] == []


@pytest.mark.parametrize("sample", ["minimal_same_grid_temporal", "minimal_joint_temporal", "minimal_sac_simulation"])
def test_unsupported_fresh_replacement_is_rejected_before_creating_order(source_client, sample):
    client, _, source = source_client
    root = Path(__file__).resolve().parents[2]
    request = json.loads((root / "sample_data" / sample / "production_order.local.json").read_text(encoding="utf-8"))
    before = client.get("/jobs").json()
    response = client.post(f"/jobs/{source}/retrain", json={
        "recipe_snapshot": request["recipe_snapshot"], "data_bindings": request["data_bindings"],
        "requested_delivery_format": request.get("requested_delivery_format"),
    })
    assert response.status_code == 422, response.text
    assert client.get("/jobs").json() == before


def test_hpo_retraining_starts_a_new_search_not_a_retry(tmp_path):
    path = tmp_path / "grid.npz"
    _dataset(path)
    request = _request(path)
    request["recipe_snapshot"]["nodes"][0]["parameters"].update(
        epochs=1, hpo={"search_space": {"lr": [0.001]}, "max_trials": 1, "timeout_seconds": 60, "seed": 9},
    )
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        source = _submit(client, request)
        first = _wait(client, source)
        assert first["status"] == "succeeded", first.get("error")
        response = client.post(f"/jobs/{source}/retrain", json={})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = _wait(client, target)
        assert result["status"] == "succeeded", result.get("error")
        assert result["summary"]["resumed_trials"] == 0
        assert result["summary"]["resume_status"] == "search_started"
        assert result["summary"]["configuration_source"]["job_id"] == source
        assert result["source_job_id"] == ""


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_real_retraining_does_not_inherit_failed_sources_training_progress(tmp_path, monkeypatch, device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    path = tmp_path / "grid.npz"
    _dataset(path)
    request = _request(path)
    request["device"] = device
    request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 3
    jobs = tmp_path / "jobs"
    replace = os.replace

    def fail_second_epoch(source, destination, *args, **kwargs):
        target = Path(destination)
        if target.parent.name == "in_progress" and target.name.endswith("-resume.json"):
            if json.loads(Path(source).read_text(encoding="utf-8"))["completed_epoch"] == 2:
                raise OSError("injected storage outage")
        return replace(source, destination, *args, **kwargs)

    with TestClient(create_app(jobs_dir=jobs, runner=_inline_runner())) as client:
        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", fail_second_epoch)
            source = _submit(client, request)
            assert _wait(client, source)["status"] == "failed"
            retrain = client.post(f"/jobs/{source}/retrain", json={})
            assert retrain.status_code == 202, retrain.text
            retrained = retrain.json()["job_id"]
            assert _wait(client, retrained)["status"] == "failed"
            assert _run_start(client, retrained)["resumed_from_epoch"] == 0
        pointers = list((jobs / source / "checkpoints" / "in_progress").glob("*-resume.json"))
        assert len(pointers) == 1
        before = hashlib.sha256(pointers[0].read_bytes()).hexdigest()
        response = client.post(f"/jobs/{retrained}/retry", json={"idempotency_key": "retry-new-order"})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = _wait(client, target)
        assert result["status"] == "succeeded", result.get("error")
        assert _run_start(client, target)["resumed_from_epoch"] == 1
        assert result["source_job_id"] == result["root_job_id"] == retrained
        assert result["summary"]["configuration_source"]["job_id"] == source
        assert result["summary"]["configuration_source"]["kind"] == "configuration_only"
        assert result["summary"]["initialization_policy"] == "fresh"
        card = client.get(f"/jobs/{target}/card").json()
        assert card["model_contract"]["configuration_source"] == result["summary"]["configuration_source"]
        assert client.get(f"/jobs/{target}/model").status_code == 200
        assert hashlib.sha256(pointers[0].read_bytes()).hexdigest() == before
