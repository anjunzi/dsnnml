"""Minimal parent/candidate CPU HTTP EWC and final-commit retry."""

import copy
import hashlib

import numpy as np
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _dataset, _request, _wait


def test_cpu_ewc_candidate_and_restart_retry(tmp_path, monkeypatch):
    from dsnnml.service.order_repository import ProductionOrderRepository

    old_path = tmp_path / "old.npz"
    arrays = _dataset(old_path)
    request = _request(old_path)
    request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 1
    parameters = request["recipe_snapshot"]["nodes"][0]["parameters"]
    new_path = tmp_path / "new.npz"
    arrays["train_targets"] = arrays["train_targets"] + .2
    np.savez_compressed(new_path, **arrays)

    def ref(path):
        return ArtifactRef.from_local_file(path.stem, path, kind="dataset", format="npz", metadata={
            "contract_id": "grid-supervised-v1", "dataset_version": "1",
            "input_variables": parameters["input_variables"],
            "output_variables": parameters["output_variables"]}).to_dict()

    body = {"artifact": ref(new_path), "reason": "tiny EWC acceptance", "epochs": 1, "batch_size": 3,
            "device": "cpu", "assessment": {"retention_data": ref(old_path), "adaptation_data": ref(new_path)},
            "cnn_ewc": {"old_training_data": ref(old_path), "lambda_ewc": 2., "sample_count": 3, "batch_size": 2}}
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        accepted = client.post("/production-orders", json=request)
        assert accepted.status_code == 202, accepted.text
        parent = accepted.json()["job_id"]
        assert _wait(client, parent)["status"] == "succeeded"
        parent_bytes = client.get(f"/jobs/{parent}/model").content
        url = f"/jobs/{parent}/candidates"
        bad = copy.deepcopy(body)
        bad.pop("assessment")
        assert client.post(url, json=bad).status_code == 422
        bad = copy.deepcopy(body)
        bad["cnn_ewc"]["old_training_data"] = ref(new_path)
        rejected = client.post(url + "/validate", json=bad)
        assert rejected.status_code == 200 and not rejected.json()["eligible"], rejected.text
        preview = client.post(url + "/validate", json=body)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "ewc_parent_train_data" in preview.json()["checked"]
        upsert = ProductionOrderRepository.upsert_run
        failed = []
        def fail(repository, info):
            if info["job_id"] != parent and info["status"] == "succeeded" and not failed:
                failed.append(info["job_id"])
                raise OSError("injected EWC final commit failure")
            return upsert(repository, info)
        with monkeypatch.context() as patch:
            patch.setattr(ProductionOrderRepository, "upsert_run", fail)
            result = client.post(url, json=body)
            assert result.status_code == 202, result.text
            source = result.json()["job_id"]
            status = _wait(client, source)
            assert status["status"] == "failed" and failed == [source], status
        source_model = (jobs / source / "onnx/blackbox_step.onnx").read_bytes()
        assert hashlib.sha256(source_model).digest() != hashlib.sha256(parent_bytes).digest()
    with TestClient(create_app(jobs_dir=jobs)) as client:
        response = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "ewc-retry"})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        status = _wait(client, target)
        assert status["status"] == "succeeded", status
        assert status["summary"]["resumed_from_epoch"] == 1
        assert not [e for e in client.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
        assert client.get(f"/jobs/{target}/model").content == source_model
        assert client.get(f"/jobs/{parent}/model").content == parent_bytes
        card = client.get(f"/jobs/{target}/card").json()
        assert card["training"]["loss"] == "standardized_target_mse_plus_ewc_penalty"
        assert card["training"]["ewc"]["sample_count"] == 3
        assert card["training"]["training_contract"] == "cnn-ewc-epoch-v1"
        assert card["evaluation"]["candidate_assessment"]["production_approved"] is False
        control_body = copy.deepcopy(body)
        control_body.pop("cnn_ewc")
        response = client.post(f"/jobs/{parent}/candidates", json=control_body)
        assert response.status_code == 202, response.text
        control = response.json()["job_id"]
        assert _wait(client, control)["status"] == "succeeded"
        control_card = client.get(f"/jobs/{control}/card").json()
        assert control_card["training"]["loss"] == "standardized_target_mse"
        assert "ewc" not in control_card["training"]
        assert client.get(f"/jobs/{control}/model").content != source_model
