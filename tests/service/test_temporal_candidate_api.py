import hashlib

import numpy as np
import onnx
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.test_temporal_field_api import recipe, wait


def artifact(root, name, shift):
    times = np.arange(40, dtype=np.float64) * .1
    fields = np.stack([np.sin(times), np.cos(times), times * .1], axis=1)[:, :, None].astype(np.float32) + shift
    path = root / (name + ".npz")
    np.savez(path, times=times, snapshots=fields)
    return ArtifactRef.from_local_file(name, path, kind="dataset", format="npz", metadata={
        "contract_id": "same-grid-temporal-v1", "dataset_version": name,
        "point_ids": ["a", "b", "c"], "field_variables": ["pressure"]}).to_dict()


def parent_job(client, root, device="cpu"):
    graph = recipe()
    graph["nodes"][1]["parameters"]["epochs"] = 1
    response = client.post("/production-orders", json={"name": "temporal parent", "recipe_snapshot": graph,
        "data_bindings": {"pod.snapshots": artifact(root, "original", 0.)}, "device": device,
        "requested_delivery_format": "onnx"})
    assert response.status_code == 202, response.text
    job = response.json()["job_id"]
    info = wait(client, job)
    assert info["status"] == "succeeded", info.get("error")
    return job


def body(root, shift=.2, assessment=True):
    value = {"artifact": artifact(root, "new", shift), "epochs": 2, "batch_size": 7,
             "lr": .001, "seed": 42, "reason": "new observed temporal fields"}
    if assessment:
        value["assessment"] = {"retention_data": artifact(root, "retention", 0.),
                               "adaptation_data": artifact(root, "adaptation", shift)}
    return value


def hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("device", ["cpu", "cuda:0"])
def test_public_process_candidate_preview_delivery_and_owned_cleanup(tmp_path, device):
    if device.startswith("cuda") and not torch.cuda.is_available():
        pytest.skip("CUDA unavailable")
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as client:
        parent = parent_job(client, tmp_path, device)
        before = hashes(jobs / parent)
        value = body(tmp_path)
        value["idempotency_key"] = "temporal-candidate"
        preview = client.post(f"/jobs/{parent}/candidates/validate", json=value)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert preview.json()["assessment_files"]["retention_data"]["sample_unit"] == "next_field_target"
        assert len(client.get("/jobs").json()["jobs"]) == 1
        response = client.post(f"/jobs/{parent}/candidates", json=value)
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        replay = client.post(f"/jobs/{parent}/candidates", json=value)
        assert replay.json()["job_id"] == child and replay.json()["idempotent_replay"]
        info = wait(client, child)
        assert info["status"] == "succeeded", info.get("error")
        assert info["summary"]["incremental"]["parent_job_id"] == parent
        assert info["summary"]["candidate_assessment"]["observation_unit"] == "next_field_target"
        card = client.get(f"/jobs/{child}/card").json()
        assert card["normalization"]["fit_split"] == "parent_train"
        assert card["training"]["resume_supported"] is True
        model = client.get(f"/jobs/{child}/model")
        assert model.status_code == 200
        onnx.checker.check_model(onnx.load_from_string(model.content))
        assert hashes(jobs / parent) == before
        # A successful candidate is a legitimate parent with root POD provenance.
        next_value = body(tmp_path, shift=.4, assessment=False)
        next_preview = client.post(f"/jobs/{child}/candidates/validate", json=next_value)
        assert next_preview.status_code == 200 and next_preview.json()["eligible"], next_preview.text
    # Cleanup follows durable success; TestClient shutdown waits for maintenance.
    assert not list((jobs / child / "checkpoints/in_progress").glob("*-resume.json"))


def test_same_training_data_preview_rejected_without_new_run(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        parent = parent_job(client, tmp_path)
        preview = client.post(f"/jobs/{parent}/candidates/validate", json=body(tmp_path, shift=0., assessment=False))
        assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
        assert preview.json()["issues"][0]["code"] == "CANDIDATE_SNAPSHOT_INVALID"
        assert len(client.get("/jobs").json()["jobs"]) == 1


def test_native_failure_resume_and_other_candidate_isolation(tmp_path, monkeypatch):
    import dsnnml.service.temporal_candidate_stages as module

    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        parent = parent_job(client, tmp_path)
        value = body(tmp_path, assessment=False)
        original = module.save_temporal_candidate

        def fail(*args, **kwargs):
            raise RuntimeError("native publish failure after final epoch")

        monkeypatch.setattr(module, "save_temporal_candidate", fail)
        response = client.post(f"/jobs/{parent}/candidates", json=value)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        assert wait(client, source)["status"] == "failed"
        before = hashes(jobs / source / "checkpoints/in_progress")
        assert before
        monkeypatch.setattr(module, "save_temporal_candidate", original)
        retry = client.post(f"/jobs/{source}/retry", json={})
        assert retry.status_code == 202, retry.text
        restored = retry.json()["job_id"]
        info = wait(client, restored)
        assert info["status"] == "succeeded", info.get("error")
        card = client.get(f"/jobs/{restored}/card").json()
        assert card["training"]["resumed_from_epoch"] == value["epochs"]
        assert not [row for row in client.get(f"/jobs/{restored}/events").json() if row["event"] == "epoch"]
        fresh = client.post(f"/jobs/{parent}/candidates", json=value)
        assert fresh.status_code == 202, fresh.text
        fresh_id = fresh.json()["job_id"]
        info = wait(client, fresh_id)
        assert info["status"] == "succeeded", info.get("error")
        card = client.get(f"/jobs/{fresh_id}/card").json()
        assert card["training"]["resumed_from_epoch"] == 0
        assert len([row for row in client.get(f"/jobs/{fresh_id}/events").json() if row["event"] == "epoch"]) == value["epochs"]
        assert before == hashes(jobs / source / "checkpoints/in_progress")


def inline_runner():
    from dsnnml.service.node_runner import NodeRunnerRegistry
    from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner

    registry = NodeRunnerRegistry()
    for component in ("PODReducer", "LSTMBlackbox", "PODDecoder"):
        registry.register(build_production_node_runner(component))
    return DefaultJobRunner(node_runners=registry)


def test_assessment_failure_retry_of_retry_reuses_owned_stages(tmp_path, monkeypatch):
    import dsnnml.service.temporal_candidate_assessment as module

    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        parent = parent_job(client, tmp_path)
        value = body(tmp_path)
        original = module.compare_temporal_models

        def fail(*args, **kwargs):
            raise RuntimeError("temporal assessment failure")

        monkeypatch.setattr(module, "compare_temporal_models", fail)
        response = client.post(f"/jobs/{parent}/candidates", json=value)
        assert response.status_code == 202, response.text
        source = response.json()["job_id"]
        assert wait(client, source)["status"] == "failed"
        before = hashes(jobs / source / "checkpoints/in_progress")
        assert before
        first_response = client.post(f"/jobs/{source}/retry", json={})
        assert first_response.status_code == 202, first_response.text
        first = first_response.json()["job_id"]
        assert wait(client, first)["status"] == "failed"
        monkeypatch.setattr(module, "compare_temporal_models", original)
        second_response = client.post(f"/jobs/{first}/retry", json={})
        assert second_response.status_code == 202, second_response.text
        second = second_response.json()["job_id"]
        info = wait(client, second)
        assert info["status"] == "succeeded", info.get("error")
        stages = client.get(f"/jobs/{second}/stages").json()
        assert all(row["cache_hit_count"] >= 1 for row in stages if row["component"] in {"PODReducer", "LSTMBlackbox"})
        assert not [row for row in client.get(f"/jobs/{second}/events").json() if row["event"] == "epoch"]
        assert before == hashes(jobs / source / "checkpoints/in_progress")
        next_value = body(tmp_path, shift=.4, assessment=False)
        preview = client.post(f"/jobs/{second}/candidates/validate", json=next_value)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        response = client.post(f"/jobs/{second}/candidates", json=next_value)
        assert response.status_code == 202, response.text
        final = wait(client, response.json()["job_id"])
        assert final["status"] == "succeeded", final.get("error")
