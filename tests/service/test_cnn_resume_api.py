"""CNN completed-epoch recovery through public Run, retry and audit APIs."""

from __future__ import annotations

import json
import os
from pathlib import Path
from threading import Event

import numpy as np
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from tests.service.test_cnn_api import _dataset, _request, _wait


def _inline_runner() -> DefaultJobRunner:
    # Keep real training and lifecycle behavior; only the worker boundary is
    # inline for deterministic local storage failure/cancellation injection.
    return DefaultJobRunner(node_runners=build_production_node_runner_registry("CNNFieldEncoder"))


def _submit(client: TestClient, request: dict) -> str:
    response = client.post("/production-orders", json=request)
    assert response.status_code == 202, response.text
    return response.json()["job_id"]


def _run_start(client: TestClient, run_id: str) -> dict:
    response = client.get(f"/jobs/{run_id}/events")
    assert response.status_code == 200, response.text
    return next(event for event in response.json() if event["event"] == "run_start")


def _epoch_manifests(jobs: Path, run_id: str) -> list[Path]:
    return list((jobs / run_id / "checkpoints" / "in_progress").glob("*-resume.json"))


def test_retry_prefers_its_declared_source_over_newer_indexed_cnn_epoch(tmp_path, monkeypatch):
    path = tmp_path / "grids.npz"
    _dataset(path)
    request = _request(path)
    request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 3
    jobs = tmp_path / "jobs"
    fail_at = {"epoch": 2}
    real_replace = os.replace

    def fail_pointer_write(source, destination, *args, **kwargs):
        target = Path(destination)
        if target.parent.name == "in_progress" and target.name.endswith("-resume.json"):
            manifest = json.loads(Path(source).read_text(encoding="utf-8"))
            if manifest["completed_epoch"] == fail_at["epoch"]:
                raise OSError("injected CNN checkpoint pointer storage outage")
        return real_replace(source, destination, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", fail_pointer_write)
        with TestClient(create_app(jobs_dir=jobs, runner=_inline_runner())) as client:
            source_id = _submit(client, request)
            source = _wait(client, source_id)
            assert source["status"] == "failed", source
            assert "checkpoint pointer storage outage" in source["error"]
            source_stage = client.get(f"/jobs/{source_id}/stages").json()[0]
            assert source_stage["status"] == "failed"
            assert client.get(f"/jobs/{source_id}/model").status_code == 409
            assert CheckpointIndex(jobs).epoch_count() == 1
            preview = client.get(f"/jobs/{source_id}/checkpoint-validation")
            assert preview.status_code == 200, preview.text
            assert preview.json()["status"] == "files_verified", preview.json()
            assert CheckpointIndex(jobs).epoch_count() == 1

            # A new order has no declared source: discover epoch 1 globally.
            fail_at["epoch"] = 3
            newer_id = _submit(client, request)
            assert _wait(client, newer_id)["status"] == "failed"
            started = _run_start(client, newer_id)
            assert started["resumed_from_epoch"] == 1
            assert started["resume_source_job_id"] == source_id

    # Rebuild the persistent index on restart. Retry the original epoch 1 Run,
    # despite a newer indexed Run with the same identity and epoch 2 available.
    app = create_app(jobs_dir=jobs)
    with TestClient(app) as client:
        response = client.post(f"/jobs/{source_id}/retry", json={
            "idempotency_key": "cnn-original-source", "reason": "storage restored",
        })
        assert response.status_code == 202, response.text
        reference = response.json()
        target_id = reference["job_id"]
        assert target_id not in {source_id, newer_id}
        assert reference["source_job_id"] == reference["root_job_id"] == source_id
        assert reference["attempt"] == 2
        target = _wait(client, target_id)
        app.state.manager.shutdown(wait=True)
        assert target["status"] == "succeeded", target.get("error")
        assert target["summary"]["resumed_from_epoch"] == 1
        assert target["summary"]["resume_status"] == "restored"
        assert target["summary"]["resume_source_job_id"] == source_id
        assert _run_start(client, target_id)["resume_source_job_id"] == source_id
        events = client.get(f"/jobs/{target_id}/events").json()
        assert [event["epoch"] for event in events if event["event"] == "epoch"] == [2, 3]
        stage = client.get(f"/jobs/{target_id}/stages").json()[0]
        assert stage["status"] == "succeeded"
        assert stage["execution_runtime"]["executor"] == "node_process"
        assert stage["execution_runtime"]["run_id"] == target_id
        assert stage["execution_fingerprint"] == source_stage["execution_fingerprint"]
        assert stage["outputs"]["summary"]["resumed_from_epoch"] == 1
        for artifact in stage["artifacts"].values():
            Path(artifact).resolve().relative_to((jobs / target_id).resolve())
        card = client.get(f"/jobs/{target_id}/card").json()
        assert card["job_id"] == card["subject_id"] == target_id
        assert card["training"]["resumed_from_epoch"] == 1
        assert card["training"]["resume_source_job_id"] == source_id
        assert client.get(f"/jobs/{target_id}/model").status_code == 200
        replay = client.post(f"/jobs/{source_id}/retry", json={
            "idempotency_key": "cnn-original-source", "reason": "storage restored",
        })
        assert replay.status_code == 202, replay.text
        assert replay.json()["job_id"] == target_id
        assert replay.json()["idempotent_replay"] is True
        assert client.get(f"/jobs/{source_id}").json()["status"] == "failed"
        assert client.get(f"/jobs/{newer_id}").json()["status"] == "failed"
        assert not _epoch_manifests(jobs, target_id)
        assert len(_epoch_manifests(jobs, source_id)) == 1
        assert len(_epoch_manifests(jobs, newer_id)) == 1


@pytest.mark.parametrize("change", ["none", "parameters", "dataset"])
def test_canceled_cnn_run_seeds_new_order_only_for_matching_training_identity(
    tmp_path, monkeypatch, change,
):
    path = tmp_path / "grids.npz"
    arrays = _dataset(path)
    request = _request(path)
    jobs = tmp_path / "jobs"
    committed = Event()
    release_storage = Event()
    real_replace = os.replace

    def slow_pointer_write(source, destination, *args, **kwargs):
        result = real_replace(source, destination, *args, **kwargs)
        target = Path(destination)
        if target.parent.name == "in_progress" and target.name.endswith("-resume.json"):
            committed.set()
            if not release_storage.wait(20):
                raise TimeoutError("test did not release CNN checkpoint storage")
        return result

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", slow_pointer_write)
        with TestClient(create_app(jobs_dir=jobs, runner=_inline_runner())) as client:
            source_id = _submit(client, request)
            try:
                assert committed.wait(15), client.get(f"/jobs/{source_id}").json()
                canceled = client.post(f"/jobs/{source_id}/cancel", json={
                    "reason": "operator cancels after one complete epoch",
                })
                assert canceled.status_code == 200, canceled.text
            finally:
                release_storage.set()
            source = _wait(client, source_id)
            assert source["status"] == "canceled", source
            source_stage = client.get(f"/jobs/{source_id}/stages").json()[0]
            assert source_stage["cancel_safe_point"] == "cnn_epoch_complete"
            assert client.get(f"/jobs/{source_id}/card").status_code == 409
            assert client.get(f"/jobs/{source_id}/model").status_code == 409
            retry = client.post(f"/jobs/{source_id}/retry", json={})
            assert retry.status_code == 409
            assert retry.json()["error"]["code"] == "JOB_NOT_RETRYABLE"

    if change == "parameters":
        request["recipe_snapshot"]["nodes"][0]["parameters"]["lr"] = 0.002
    elif change == "dataset":
        # Checksum is optional: identical URI/version still must compare bytes.
        arrays["train_grids"][0, 0, 0, 0] += 3
        np.savez_compressed(path, **arrays)
    with TestClient(create_app(jobs_dir=jobs)) as client:
        target_id = _submit(client, request)
        assert target_id != source_id
        target = _wait(client, target_id)
        assert target["status"] == "succeeded", target.get("error")
        summary = target["summary"]
        assert summary["resumed_from_epoch"] == (1 if change == "none" else 0)
        assert summary["resume_source_job_id"] == (source_id if change == "none" else "")
        if change == "dataset":
            assert summary["resume_status"] == "checkpoint_training_fingerprint_mismatch"
        target_stage = client.get(f"/jobs/{target_id}/stages").json()[0]
        assert target_stage["execution_runtime"]["executor"] == "node_process"
        assert (target_stage["execution_fingerprint"] == source_stage["execution_fingerprint"]) == (
            change != "parameters"
        )
        assert _run_start(client, target_id)["resumed_from_epoch"] == summary["resumed_from_epoch"]
        assert client.get(f"/jobs/{target_id}/model").status_code == 200
        assert client.get(f"/jobs/{source_id}").json()["status"] == "canceled"
