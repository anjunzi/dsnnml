import copy
import hashlib
import json

import numpy as np
import onnx
import pandas as pd
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from dsnnml.training.logger import TrainingLogger
from tests.service.test_cnn_api import _wait
from tests.service.test_lstm_snapshot_api import _request, _submit


def _artifact(path, version):
    return {"artifact_id": version, "uri": path.as_uri(), "kind": "dataset", "format": "parquet",
            "checksum": "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest(),
            "metadata": {"contract_id": "timeseries-supervised-v1", "dataset_version": version,
                         "input_variables": ["speed", "fuel"], "output_variables": ["thrust"]}}


def _body(root):
    parent_data = root / "windows.parquet"
    frame = pd.read_parquet(parent_data)
    frame["thrust"] += .5
    new_data = root / "new.parquet"
    frame.to_parquet(new_data)
    frame["thrust"] += .2
    evaluation = root / "evaluation.parquet"
    frame.to_parquet(evaluation)
    return {"artifact": _artifact(new_data, "new-training-v1"), "reason": "新工况候选测试",
            "epochs": 2, "batch_size": 8, "lr": .0001, "seed": 19,
            "assessment": {"retention_data": _artifact(parent_data, "old-scene-v1"),
                           "adaptation_data": _artifact(evaluation, "new-scene-v1")}}


def _hashes(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in root.rglob("*") if path.is_file()}


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_lstm_parent_preview_candidate_assessment_and_retrain_chain(tmp_path, device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    jobs = tmp_path / "jobs"
    request = _request(tmp_path, seed=19)
    request["device"] = device
    if device == "cpu":
        request["initialization_policy"] = "fresh"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        parent, _ = _submit(client, request)
        before = _hashes(jobs / parent)
        body = _body(tmp_path)
        body["idempotency_key"] = "lstm-candidate-1"
        report = client.post(f"/jobs/{parent}/candidates/validate", json=body).json()
        assert report["eligible"], json.dumps(report, ensure_ascii=False, indent=2)
        assert report["resolved_device"] == device
        assert report["assessment_status"] == "files_validated"
        assert report["assessment_files"]["retention_data"]["sample_unit"] == "window_step"
        assert report["assessment_files"]["retention_data"]["test_windows"] > 0
        assert len(client.get("/jobs").json()["jobs"]) == 1
        response = client.post(f"/jobs/{parent}/candidates", json=body)
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        result = _wait(client, child)
        assert result["status"] == "succeeded", result.get("error")
        assert client.post(f"/jobs/{parent}/candidates", json=body).json()["job_id"] == child
        lineage = result["summary"]["incremental"]
        assert lineage["parent_job_id"] == parent and lineage["optimizer"] == "new_AdamW"
        assert lineage["normalization"] == "frozen_parent_training_statistics"
        assert lineage["retention_regression_evaluated"] is True and not lineage["auto_publish"]
        assessment = result["summary"]["candidate_assessment"]
        assert assessment["state_reset"] == "each_window"
        assert assessment["scope"] == "fixed_test_windows_empirical_comparison"
        assert not assessment["production_approved"]
        parent_snapshot = torch.load(jobs / parent / "lstm/lstm_blackbox.pt", map_location="cpu", weights_only=True)
        child_snapshot = torch.load(jobs / child / "lstm/lstm_blackbox.pt", map_location="cpu", weights_only=True)
        assert parent_snapshot["dataset_fingerprint"] != child_snapshot["dataset_fingerprint"]
        for key in ("input_mean", "input_std", "output_mean", "output_std"):
            np.testing.assert_array_equal(parent_snapshot["state_dict"][key].numpy(), child_snapshot["state_dict"][key].numpy())
        card = client.get(f"/jobs/{child}/card").json()
        assert card["training"]["incremental"] == lineage
        assert card["evaluation"]["candidate_assessment"] == assessment
        onnx.checker.check_model(onnx.load_from_string(client.get(f"/jobs/{child}/model").content))
        assert _hashes(jobs / parent) == before
        if device == "cpu":
            retrain = client.post(f"/jobs/{child}/retrain", json={})
            assert retrain.status_code == 202, retrain.text
            retrained = _wait(client, retrain.json()["job_id"])
            assert retrained["status"] == "succeeded", retrained.get("error")
            assert "incremental" not in retrained["summary"]
            assert retrained["summary"]["configuration_source"]["removed_parent_settings"] == ["network.incremental"]
            assert _hashes(jobs / parent) == before


def test_same_window_data_and_invalid_assessment_are_rejected_by_preview(tmp_path):
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=runner)) as client:
        parent, _ = _submit(client, _request(tmp_path))
        body = _body(tmp_path)
        identical = copy.deepcopy(body)
        same_values = tmp_path / "same-values-gzip.parquet"
        pd.read_parquet(tmp_path / "windows.parquet").to_parquet(same_values, compression="gzip")
        identical["artifact"] = _artifact(same_values, "renamed-but-same-values")
        assert identical["artifact"]["checksum"] != _artifact(tmp_path / "windows.parquet", "original")["checksum"]
        report = client.post(f"/jobs/{parent}/candidates/validate", json=identical).json()
        assert not report["eligible"] and report["issues"][0]["code"] == "CANDIDATE_SNAPSHOT_INVALID"
        body["assessment"]["retention_data"]["checksum"] = "sha256:" + "0" * 64
        report = client.post(f"/jobs/{parent}/candidates/validate", json=body).json()
        assert not report["eligible"] and report["issues"][0]["code"] == "CANDIDATE_RETENTION_DATA_INVALID"
        assert len(client.get("/jobs").json()["jobs"]) == 1


@pytest.mark.parametrize("mutation", ["pinn", "not_trainable", "hpo", "joint"])
def test_lstm_candidate_contract_does_not_open_unsupported_graphs(tmp_path, mutation):
    request = _request(tmp_path)
    graph = request["recipe_snapshot"]
    node = graph["nodes"][0]
    if mutation == "pinn":
        graph["nodes"].append({"node_id": "physics", "component": "PINNConstraint", "kind": "physics_constraint",
                               "parameters": {"target_node": "network", "equations": ["mass_conservation"], "lambda_pde": .1}})
    elif mutation == "not_trainable":
        node["trainable"] = False
    elif mutation == "hpo":
        node["parameters"]["hpo"] = {}
    else:
        graph["training_mode"] = "joint"
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        declaration = client.post("/model-graphs/validate", json={"graph": graph}).json()
        if declaration.get("training_capabilities"):
            mode = next(item for item in declaration["training_capabilities"]["modes"] if item["operation"] == "fine_tune")
            assert mode["status"] == "unsupported"
        node["parameters"]["incremental"] = {"parent_job_id": "parent", "checkpoint_sha256": "a" * 64,
                                              "model_sha256": "b" * 64, "reason": "not supported"}
        response = client.post("/production-orders", json=request)
        assert response.status_code == 422, response.text
        assert not client.get("/jobs").json()["jobs"]


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_candidate_new_orders_do_not_resume_other_orders_but_retry_own_epoch(tmp_path, monkeypatch, device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    jobs = tmp_path / "jobs"
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    request = _request(tmp_path, seed=19)
    request["device"] = device
    with TestClient(create_app(jobs_dir=jobs, runner=runner)) as client:
        parent, _ = _submit(client, request)
        before = _hashes(jobs / parent)
        body = _body(tmp_path)
        body.pop("assessment")
        original = TrainingLogger.epoch

        def fail_after_progress(self, record):
            if record["epoch"] == 2:
                raise RuntimeError("injected candidate failure after one saved epoch")
            return original(self, record)

        monkeypatch.setattr(TrainingLogger, "epoch", fail_after_progress)
        response = client.post(f"/jobs/{parent}/candidates", json=body)
        assert response.status_code == 202, response.text
        failed = response.json()["job_id"]
        assert _wait(client, failed)["status"] == "failed"
        monkeypatch.setattr(TrainingLogger, "epoch", original)
        source_hashes = _hashes(jobs / failed)
        new_order = client.post(f"/jobs/{parent}/candidates", json=body).json()["job_id"]
        fresh = _wait(client, new_order)
        assert fresh["status"] == "succeeded", fresh.get("error")
        assert fresh["summary"]["resumed_from_epoch"] == 0
        retried = client.post(f"/jobs/{failed}/retry", json={"reason": "retry after transient failure"})
        assert retried.status_code == 202, retried.text
        result = _wait(client, retried.json()["job_id"])
        assert result["status"] == "succeeded", result.get("error")
        assert result["summary"]["resumed_from_epoch"] == 1
        assert result["summary"]["resume_source_job_id"] == failed
        assert result["summary"]["incremental"]["parent_job_id"] == parent
        assert _hashes(jobs / parent) == before
        assert _hashes(jobs / failed) == source_hashes
