"""Real fixed-field candidate API, delivery, and owned retry lifecycle."""

import hashlib

import numpy as np
import onnx
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.models.reduction import PODReducer
from dsnnml.service.app import create_app
from dsnnml.training.logger import TrainingLogger
from tests.service.test_gnn_snapshot import arrays
from tests.service.test_gnn_snapshot_api import inline_runner, request
from tests.service.test_service_e2e import _wait_terminal


def hashes(root):
    return {str(path.relative_to(root)): hashlib.sha256(path.read_bytes()).hexdigest() for path in root.rglob("*") if path.is_file()}


def artifact(path, shift):
    conditions, fields, *_ = arrays()
    np.savez_compressed(path, conditions=conditions + shift, fields=fields + shift)
    return ArtifactRef.from_local_file(path.stem, path, kind="dataset", format="npz", metadata={
        "contract_id": "annulus-field-pairs-v1", "dataset_version": path.stem,
        "condition_variables": ["position", "angle"], "field_variables": ["pressure"],
        "topology": {"n_rings": 3, "n_sectors": 4, "n_vars": 1},
    }).to_dict()


def body(root, assessment=False):
    value = {"artifact": artifact(root / "candidate-data.npz", .1), "reason": "new field operating conditions",
             "epochs": 2, "batch_size": 4, "lr": .0001, "seed": 42}
    if assessment:
        value["assessment"] = {"retention_data": artifact(root / "retention.npz", 0.),
                               "adaptation_data": artifact(root / "adaptation.npz", .1)}
    return value


def parent_job(client, root, **kwargs):
    response = client.post("/production-orders", json=request(root, **kwargs))
    assert response.status_code == 202, response.text
    job = response.json()["job_id"]
    result = _wait_terminal(client, job)
    assert result["status"] == "succeeded", result.get("error")
    # Success is published before deferred cleanup of this parent's progress.
    # Settle this test-owned task before hashing all parent files; do not
    # exclude checkpoints from the preservation assertion.
    manager = client.app.state.manager
    with manager._lock:
        future = manager._futures.get(job)
    if future is not None:
        future.result(timeout=10)
    return job


@pytest.mark.parametrize("device,aggregator,pinn", [("cpu", "sage", False), ("cuda:0", "gat", False),
                                                    ("cpu", "sage", True), ("cuda:0", "gat", True)])
def test_real_process_candidate_preflight_delivery_and_fresh_retrain(tmp_path, device, aggregator, pinn):
    if device != "cpu" and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        parent = parent_job(client, tmp_path, device=device, aggregator=aggregator, pinn=pinn)
        before = hashes(jobs / parent)
        value = body(tmp_path, assessment=True)
        value["idempotency_key"] = "fixed-field-candidate"
        preview = client.post(f"/jobs/{parent}/candidates/validate", json=value)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert preview.json()["assessment_files"]["retention_data"]["sample_unit"] == "field_sample"
        assert ("frozen_parent_physics_contract" in preview.json()["checked"]) is pinn
        assert len(client.get("/jobs").json()["jobs"]) == 1
        response = client.post(f"/jobs/{parent}/candidates", json=value)
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        replay = client.post(f"/jobs/{parent}/candidates", json=value)
        assert replay.json()["job_id"] == child and replay.json()["idempotent_replay"]
        result = _wait_terminal(client, child)
        assert result["status"] == "succeeded", result.get("error")
        lineage = result["summary"]["incremental"]
        assert lineage["parent_job_id"] == parent and lineage["pod_policy"] == "frozen_parent_basis_and_mean"
        assert not lineage["auto_publish"] and lineage["catastrophic_forgetting_evaluated"]
        card = client.get(f"/jobs/{child}/card").json()
        assert card["training"]["incremental"] == lineage
        assert card["evaluation"]["candidate_assessment"] == result["summary"]["candidate_assessment"]
        onnx.checker.check_model(onnx.load_from_string(client.get(f"/jobs/{child}/model").content))
        old = torch.load(jobs / parent / "gnn/gnn_field.pt", map_location="cpu", weights_only=True)
        new = torch.load(jobs / child / "gnn/gnn_field.pt", map_location="cpu", weights_only=True)
        if pinn:
            assert old["physics_contract"] == new["physics_contract"] == lineage["physics_contract"]
            assert card["physics"]["physics_contract"] == old["physics_contract"]
            assessment = result["summary"]["candidate_assessment"]
            assert assessment["physics_contract"] == old["physics_contract"] and assessment["schema_version"] == "1.1"
            assert all("physics_diagnostics" in details for details in assessment["datasets"].values())
        assert all(torch.equal(value, new["pod"]["state_dict"][key]) for key, value in old["pod"]["state_dict"].items())
        assert not list((jobs / child / "checkpoints/in_progress").glob("*-resume.json"))
        assert hashes(jobs / parent) == before
        if device == "cpu":
            response = client.post(f"/jobs/{child}/retrain", json={})
            assert response.status_code == 202, response.text
            fresh = _wait_terminal(client, response.json()["job_id"])
            assert fresh["status"] == "succeeded", fresh.get("error")
            assert "incremental" not in fresh["summary"]
            assert fresh["summary"]["configuration_source"]["removed_parent_settings"] == [
                "network.incremental", "network.batch_size", "network.seed"]


@pytest.mark.parametrize("pinn", [False, True])
def test_own_epoch_retry_and_other_candidate_isolation(tmp_path, monkeypatch, pinn):
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        parent = parent_job(client, tmp_path, pinn=pinn)
        before = hashes(jobs / parent)
        monkeypatch.setattr(PODReducer, "fit", lambda *a, **kw: pytest.fail("candidate refitted POD"))
        value = body(tmp_path)
        original = TrainingLogger.epoch
        def fail(log, record):
            original(log, record)
            if record["epoch"] == 1:
                raise RuntimeError("injected completed candidate epoch failure")
        monkeypatch.setattr(TrainingLogger, "epoch", fail)
        response = client.post(f"/jobs/{parent}/candidates", json=value)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        failed = _wait_terminal(client, source)
        assert failed["status"] == "failed" and "injected" in failed["error"]
        source_progress = hashes(jobs / source / "checkpoints/in_progress")
        monkeypatch.setattr(TrainingLogger, "epoch", original)
        other = client.post(f"/jobs/{parent}/candidates", json=value).json()["job_id"]
        unrelated = _wait_terminal(client, other)
        assert unrelated["status"] == "succeeded", unrelated.get("error")
        assert unrelated["summary"]["resumed_from_epoch"] == 0
        response = client.post(f"/jobs/{source}/retry", json={})
        assert response.status_code == 202, response.text
        retry = response.json()["job_id"]
        restored = _wait_terminal(client, retry)
        assert restored["status"] == "succeeded", restored.get("error")
        assert restored["summary"]["resumed_from_epoch"] == 1
        assert restored["summary"]["resume_source_job_id"] == source
        events = client.get(f"/jobs/{retry}/events").json()
        assert [event["epoch"] for event in events if event["event"] == "epoch"] == [2]
        assert hashes(jobs / source / "checkpoints/in_progress") == source_progress
        assert hashes(jobs / parent) == before


def test_preview_rejects_same_training_and_parent_with_disabled_physics(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=inline_runner())) as client:
        parent = parent_job(client, tmp_path)
        value = body(tmp_path)
        value["artifact"] = artifact(tmp_path / "unchanged.npz", 0.)
        preview = client.post(f"/jobs/{parent}/candidates/validate", json=value).json()
        assert not preview["eligible"] and preview["issues"][0]["code"] == "CANDIDATE_SNAPSHOT_INVALID"
        # Separate source path to avoid mutating an existing parent's data.
        other = tmp_path / "physics"
        other.mkdir()
        disabled = request(other, pinn=True)
        next(node for node in disabled["recipe_snapshot"]["nodes"] if node["component"] == "PINNConstraint")["parameters"]["lambda_pde"] = 0
        submitted = client.post("/production-orders", json=disabled)
        assert submitted.status_code == 202, submitted.text
        physics = submitted.json()["job_id"]
        assert _wait_terminal(client, physics)["status"] == "succeeded"
        response = client.post(f"/jobs/{physics}/candidates", json=body(other))
        assert response.status_code == 422 and response.json()["error"]["code"] == "CANDIDATE_PARENT_UNSUPPORTED"


@pytest.mark.parametrize("pinn", [False, True])
def test_assessment_failure_retry_of_retry_reuses_owned_stages(tmp_path, monkeypatch, pinn):
    from dsnnml.service import gnn_candidate_assessment

    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        parent = parent_job(client, tmp_path, pinn=pinn)
        value = body(tmp_path, assessment=True)
        original = gnn_candidate_assessment.compare_gnn_models
        def failed(*a, **kw):
            raise RuntimeError("injected field assessment failure")
        monkeypatch.setattr(gnn_candidate_assessment, "compare_gnn_models", failed)
        response = client.post(f"/jobs/{parent}/candidates", json=value)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        result = _wait_terminal(client, source)
        assert result["status"] == "failed" and "assessment failure" in result["error"]
        progress = hashes(jobs / source / "checkpoints/in_progress")
        assert progress
        first = client.post(f"/jobs/{source}/retry", json={}).json()["job_id"]
        assert _wait_terminal(client, first)["status"] == "failed"
        monkeypatch.setattr(gnn_candidate_assessment, "compare_gnn_models", original)
        second = client.post(f"/jobs/{first}/retry", json={}).json()["job_id"]
        result = _wait_terminal(client, second)
        assert result["status"] == "succeeded", result.get("error")
        stages = client.get(f"/jobs/{second}/stages").json()
        assert all(item["cache_hit_count"] >= 1 for item in stages if item["component"] in {"PODReducer", "GNNTopologyModel"})
        assert not [event for event in client.get(f"/jobs/{second}/events").json() if event["event"] == "epoch"]
        assert progress == hashes(jobs / source / "checkpoints/in_progress")
        # A restored successful candidate is itself a valid pinned parent.
        preview = client.get(f"/jobs/{second}/candidate-parent-validation").json()
        assert preview["eligible"], preview
        next_body = dict(value)
        next_body["artifact"] = artifact(tmp_path / "third-dataset.npz", .2)
        response = client.post(f"/jobs/{second}/candidates", json=next_body)
        assert response.status_code == 202, response.text
        result = _wait_terminal(client, response.json()["job_id"])
        assert result["status"] == "succeeded", result.get("error")
        assert result["summary"]["incremental"]["parent_job_id"] == second
