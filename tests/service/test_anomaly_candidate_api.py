"""Actual candidate lifecycle, separate from native snapshot availability."""

import copy
import hashlib

import numpy as np
import onnx
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.training.logger import TrainingLogger
from tests.service.test_anomaly_api import _dataset, _request, _wait
from tests.service.test_anomaly_resume_api import _inline_runner


def _hashes(path):
    return {str(file.relative_to(path)): hashlib.sha256(file.read_bytes()).hexdigest()
            for file in path.rglob("*") if file.is_file()}


def _artifact(path, shift=0.):
    arrays = _dataset(path)
    if shift:
        for name in ("train_windows", "calibration_windows", "test_windows"):
            arrays[name] += shift
        np.savez_compressed(path, **arrays)
    return ArtifactRef.from_local_file(path.stem, path, kind="dataset", format="npz", metadata={
        "contract_id": "window-anomaly-v1", "dataset_version": path.stem,
        "sensor_variables": ["sensor_1", "sensor_2", "sensor_3"],
    }).to_dict()


def _body(root):
    return {"artifact": _artifact(root / "new-training.npz", .1), "reason": "new normal operating regime",
            "epochs": 2, "batch_size": 4, "lr": .0001, "seed": 42,
            "assessment": {"retention_data": _artifact(root / "retention.npz"),
                           "adaptation_data": _artifact(root / "adaptation.npz", .1)}}


def _parent(client, root, device="cpu"):
    path = root / "parent-data.npz"
    _dataset(path)
    request = _request(path)
    request["device"] = device
    response = client.post("/production-orders", json=request)
    assert response.status_code == 202, response.text
    job = response.json()["job_id"]
    result = _wait(client, job)
    assert result["status"] == "succeeded", result.get("error")
    # SUCCEEDED is committed before deferred checkpoint cleanup. Settle only
    # this test-owned parent before capturing every file, including progress;
    # never weaken failed-source integrity assertions or change API semantics.
    manager = client.app.state.manager
    with manager._lock:
        future = manager._futures.get(job)
    if future is not None:
        future.result(timeout=10)
    return job


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_preview_candidate_assessment_idempotency_and_retrain(tmp_path, device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        parent = _parent(client, tmp_path, device)
        before = _hashes(jobs / parent)
        body = _body(tmp_path)
        body["idempotency_key"] = "anomaly-candidate"
        preview = client.post(f"/jobs/{parent}/candidates/validate", json=body)
        assert preview.status_code == 200, preview.text
        assert preview.json()["eligible"], preview.json()
        assert preview.json()["assessment_status"] == "files_validated"
        assert preview.json()["assessment_files"]["retention_data"]["sample_unit"] == "window"
        assert len(client.get("/jobs").json()["jobs"]) == 1
        response = client.post(f"/jobs/{parent}/candidates", json=body)
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        replay = client.post(f"/jobs/{parent}/candidates", json=body)
        assert replay.json()["job_id"] == child and replay.json()["idempotent_replay"]
        result = _wait(client, child)
        assert result["status"] == "succeeded", result.get("error")
        lineage = result["summary"]["incremental"]
        assert lineage["parent_job_id"] == parent and lineage["optimizer"] == "new_Adam"
        assert not lineage["auto_publish"]
        assessment = result["summary"]["candidate_assessment"]
        assert assessment["threshold_policy"] == "each_delivered_model_fixed_threshold"
        assert assessment["datasets"]["retention_data"]["sample_count"] == 12
        old = torch.load(jobs / parent / "anomaly/transformer_anomaly.pt", map_location="cpu", weights_only=True)
        new = torch.load(jobs / child / "anomaly/transformer_anomaly.pt", map_location="cpu", weights_only=True)
        for key in ("normalization_mean", "normalization_scale"):
            assert torch.equal(old[key], new[key])
        assert old["dataset_fingerprint"]["training_sha256"] != new["dataset_fingerprint"]["training_sha256"]
        card = client.get(f"/jobs/{child}/card").json()
        assert card["normalization"]["source"] == "frozen_parent_training_statistics"
        assert card["training"]["incremental"] == lineage
        assert card["evaluation"]["candidate_assessment"] == assessment
        assert new["calibration"]["source"] == "calibration_windows_only"
        assert new["calibration"]["quantile"] == old["calibration"]["quantile"]
        onnx.checker.check_model(onnx.load_from_string(client.get(f"/jobs/{child}/model").content))
        assert _hashes(jobs / parent) == before
        if device == "cpu":
            retrain = client.post(f"/jobs/{child}/retrain", json={})
            assert retrain.status_code == 202, retrain.text
            result = _wait(client, retrain.json()["job_id"])
            assert result["status"] == "succeeded", result.get("error")
            assert "incremental" not in result["summary"]
            assert result["summary"]["configuration_source"]["removed_parent_settings"] == ["detector.incremental"]


def test_candidate_never_fits_new_normalization(tmp_path, monkeypatch):
    from dsnnml.training.anomaly_data import AnomalyDataset

    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=_inline_runner())) as client:
        parent = _parent(client, tmp_path)

        def forbidden(*args, **kwargs):
            raise AssertionError("candidate must use frozen parent statistics")

        monkeypatch.setattr(AnomalyDataset, "training_statistics", forbidden)
        body = _body(tmp_path)
        submitted = client.post(f"/jobs/{parent}/candidates", json=body)
        assert submitted.status_code == 202, submitted.text
        result = _wait(client, submitted.json()["job_id"])
        assert result["status"] == "succeeded", result.get("error")


def test_preview_rejects_same_training_even_when_test_and_compression_change(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=_inline_runner())) as client:
        parent = _parent(client, tmp_path)
        body = _body(tmp_path)
        path = tmp_path / "same-training.npz"
        arrays = _dataset(path)
        arrays["test_windows"] += 1.
        np.savez(path, **arrays)
        ref = ArtifactRef.from_value(body["artifact"])
        body["artifact"] = ArtifactRef.from_local_file("same-training", path, kind="dataset", format="npz",
                                                      metadata=ref.metadata).to_dict()
        result = client.post(f"/jobs/{parent}/candidates/validate", json=body).json()
        assert not result["eligible"] and result["issues"][0]["code"] == "CANDIDATE_SNAPSHOT_INVALID"
        assert len(client.get("/jobs").json()["jobs"]) == 1


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_new_candidate_does_not_restore_other_candidate_but_retry_restores_own_epoch(tmp_path, monkeypatch, device):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=_inline_runner())) as client:
        parent = _parent(client, tmp_path, device)
        parent_files = _hashes(jobs / parent)
        body = _body(tmp_path)
        body.pop("assessment")
        original = TrainingLogger.epoch
        def fail(self, record):
            original(self, record)
            if record["epoch"] == 1:
                raise RuntimeError("injected after one completed candidate epoch")
        monkeypatch.setattr(TrainingLogger, "epoch", fail)
        submitted = client.post(f"/jobs/{parent}/candidates", json=body)
        assert submitted.status_code == 202, submitted.text
        source = submitted.json()["job_id"]
        assert _wait(client, source)["status"] == "failed"
        monkeypatch.setattr(TrainingLogger, "epoch", original)
        source_files = _hashes(jobs / source)
        fresh = client.post(f"/jobs/{parent}/candidates", json=body).json()["job_id"]
        result = _wait(client, fresh)
        assert result["status"] == "succeeded", result.get("error")
        assert result["summary"]["resumed_from_epoch"] == 0
        retry = client.post(f"/jobs/{source}/retry", json={"reason": "storage recovered"})
        assert retry.status_code == 202, retry.text
        result = _wait(client, retry.json()["job_id"])
        assert result["status"] == "succeeded", result.get("error")
        assert result["summary"]["resumed_from_epoch"] == 1
        assert result["summary"]["resume_source_job_id"] == source
        assert _hashes(jobs / parent) == parent_files and _hashes(jobs / source) == source_files


@pytest.mark.parametrize("role", ["retention_data", "adaptation_data"])
def test_preview_rejects_mutated_assessment_without_creating_job(tmp_path, role):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=_inline_runner())) as client:
        parent = _parent(client, tmp_path)
        body = _body(tmp_path)
        ref = ArtifactRef.from_value(body["assessment"][role])
        with ref.local_path().open("ab") as stream:
            stream.write(b"changed after SHA pinning")
        response = client.post(f"/jobs/{parent}/candidates/validate", json=body)
        assert response.status_code == 200, response.text
        report = response.json()
        assert not report["eligible"]
        assert report["issues"][0]["code"] == "CANDIDATE_" + role.upper() + "_INVALID"
        assert len(client.get("/jobs").json()["jobs"]) == 1


def test_assessment_failure_retains_completed_epochs_for_delivery_only_retry(tmp_path, monkeypatch):
    from dsnnml.service import anomaly_candidate_assessment

    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=_inline_runner())) as client:
        parent = _parent(client, tmp_path)
        body = _body(tmp_path)
        real_compare = anomaly_candidate_assessment.compare_anomaly_models
        def fail(*args, **kwargs):
            raise OSError("injected assessment failure")
        monkeypatch.setattr(anomaly_candidate_assessment, "compare_anomaly_models", fail)
        response = client.post(f"/jobs/{parent}/candidates", json=body)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        assert _wait(client, source)["status"] == "failed"
        monkeypatch.setattr(anomaly_candidate_assessment, "compare_anomaly_models", real_compare)
        retry = client.post(f"/jobs/{source}/retry", json={}).json()["job_id"]
        result = _wait(client, retry)
        assert result["status"] == "succeeded", result.get("error")
        assert result["summary"]["resumed_from_epoch"] == 2
        assert not [event for event in client.get(f"/jobs/{retry}/events").json() if event["event"] == "epoch"]


@pytest.mark.parametrize("mutation", ["hpo", "joint", "not_trainable"])
def test_unsupported_candidate_graph_is_not_admitted(tmp_path, mutation):
    path = tmp_path / "data.npz"
    _dataset(path)
    request = _request(path)
    graph = request["recipe_snapshot"]
    node = graph["nodes"][0]
    if mutation == "hpo":
        node["parameters"]["hpo"] = {}
    elif mutation == "joint":
        graph["training_mode"] = "joint"
    else:
        node["trainable"] = False
    node["parameters"]["incremental"] = {"parent_job_id": "parent", "checkpoint_sha256": "a" * 64,
                                          "model_sha256": "b" * 64, "reason": "invalid"}
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        response = client.post("/production-orders", json=copy.deepcopy(request))
        assert response.status_code == 422, response.text
        assert not client.get("/jobs").json()["jobs"]
