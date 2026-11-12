"""Bounded real CPU EWC recovery; injected safe-point failures, not hard kills."""

import json
from threading import Event

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_cnn_api import _dataset, _request, _wait
from tests.service.test_cnn_resume_api import _inline_runner


def setup(tmp_path, *, batch=False, head=False):
    path = tmp_path / "old.npz"
    arrays = _dataset(path)
    request = _request(path)
    params = request["recipe_snapshot"]["nodes"][0]["parameters"]
    params.update(epochs=1, checkpoint_interval_batches=int(batch))
    arrays["train_targets"] += .2
    new = tmp_path / "new.npz"
    np.savez_compressed(new, **arrays)
    def ref(path):
        return ArtifactRef.from_local_file(path.stem, path, kind="dataset", format="npz", metadata={
            "contract_id": "grid-supervised-v1", "dataset_version": "1",
            "input_variables": params["input_variables"], "output_variables": params["output_variables"]}).to_dict()
    body = {"artifact": ref(new), "reason": "EWC safe-point acceptance", "epochs": 2, "batch_size": 3,
            "device": "cpu", "assessment": {"retention_data": ref(path), "adaptation_data": ref(new)},
            "cnn_ewc": {"old_training_data": ref(path), "lambda_ewc": 2., "sample_count": 3, "batch_size": 2}}
    if head:
        body["cnn_update_policy"] = {"mode": "head_only", "batch_norm_statistics": "freeze"}
    return request, body, path


def submit(client, url, body):
    result = client.post(url, json=body)
    assert result.status_code == 202, result.text
    return result.json()["job_id"]


@pytest.mark.parametrize("mode", ["epoch", "batch", "batch_head"])
def test_mid_training_restart_matches_uninterrupted(tmp_path, monkeypatch, mode):
    batch = mode != "epoch"
    request, body, old_path = setup(tmp_path, batch=batch, head=mode == "batch_head")
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=_inline_runner())) as client:
        parent = submit(client, "/production-orders", request)
        assert _wait(client, parent)["status"] == "succeeded"
        parent_bytes = client.get(f"/jobs/{parent}/model").content
        save = RunCheckpointStore.save
        failed = []
        def interrupt(store, payload, **kwargs):
            result = save(store, payload, **kwargs)
            if "ewc_state" in payload and not failed:
                failed.append(kwargs)
                raise OSError("injected EWC completed progress failure")
            return result
        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", interrupt)
            source = submit(client, f"/jobs/{parent}/candidates", body)
            status = _wait(client, source)
            assert status["status"] == "failed", status
        expected_progress = {"completed_epoch": 0, "completed_batches": 1} if batch else {"completed_epoch": 1}
        assert failed == [expected_progress]
        checkpoint_dir = jobs / source / "checkpoints/in_progress"
        manifest_path = next(checkpoint_dir.glob("*-resume.json"))
        manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
        state = torch.load(checkpoint_dir / manifest["checkpoint_file"], map_location="cpu", weights_only=True)
        assert state["ewc_state"]["batches_seen"] == 2
        if mode == "batch_head":
            assert set(state["ewc_state"]["anchor"]) == {"head.weight", "head.bias"}
        files_before = {p: p.read_bytes() for p in checkpoint_dir.iterdir() if p.is_file()}
        assert client.get(f"/jobs/{source}/model").status_code == 409
    with TestClient(create_app(jobs_dir=jobs)) as client:
        if mode == "epoch":
            raw = old_path.read_bytes()
            try:
                old_path.write_bytes(b"old EWC source unavailable")
                invalid = submit(client, f"/jobs/{source}/retry", {"idempotency_key": "old-source-changed"})
                assert _wait(client, invalid)["status"] == "failed"
                assert not [e for e in client.get(f"/jobs/{invalid}/events").json() if e["event"] == "epoch"]
                assert client.get(f"/jobs/{invalid}/model").status_code == 409
            finally:
                old_path.write_bytes(raw)
        target = submit(client, f"/jobs/{source}/retry", {"idempotency_key": "ewc-mid-retry"})
        status = _wait(client, target)
        assert status["status"] == "succeeded", status
        assert status["summary"]["resumed_from_epoch"] == (0 if batch else 1)
        if batch:
            assert status["summary"]["resumed_from_batch"] == 1
        assert status["summary"]["resume_source_job_id"] == source
        control = submit(client, f"/jobs/{parent}/candidates", body)
        assert _wait(client, control)["status"] == "succeeded"
        actual = client.get(f"/jobs/{target}/card").json()
        expected = client.get(f"/jobs/{control}/card").json()
        assert actual["training"]["history"] == expected["training"]["history"]
        assert actual["training"]["ewc"] == expected["training"]["ewc"]
        assert client.get(f"/jobs/{target}/model").content == client.get(f"/jobs/{control}/model").content
        assert client.get(f"/jobs/{parent}/model").content == parent_bytes
        assert all(p.read_bytes() == raw for p, raw in files_before.items())
        if mode == "batch_head":
            original = torch.load(jobs / parent / "cnn/cnn_field.pt", map_location="cpu", weights_only=True)
            trained = torch.load(jobs / target / "cnn/cnn_field.pt", map_location="cpu", weights_only=True)
            assert all(torch.equal(value, trained["state_dict"][name]) for name, value in original["state_dict"].items()
                       if not name.startswith("head."))


def test_cancel_ewc_candidate_is_not_retryable(tmp_path, monkeypatch):
    request, body, _ = setup(tmp_path, batch=True)
    body["epochs"] = 1
    ready, release = Event(), Event()
    save = RunCheckpointStore.save
    def gated(store, payload, **kwargs):
        result = save(store, payload, **kwargs)
        if "ewc_state" in payload:
            ready.set()
            if not release.wait(30):
                raise RuntimeError("EWC test gate timed out")
        return result
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=_inline_runner())) as client:
        parent = submit(client, "/production-orders", request)
        assert _wait(client, parent)["status"] == "succeeded"
        before = client.get(f"/jobs/{parent}/model").content
        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", gated)
            target = submit(client, f"/jobs/{parent}/candidates", body)
            try:
                assert ready.wait(30)
                assert client.post(f"/jobs/{target}/cancel", json={"reason": "EWC acceptance"}).status_code in (200, 202)
            finally:
                release.set()
            assert _wait(client, target)["status"] == "canceled"
        assert client.get(f"/jobs/{target}/model").status_code == 409
        assert client.get(f"/jobs/{target}/card").status_code == 409
        assert client.post(f"/jobs/{target}/retry", json={}).status_code == 409
        assert client.get(f"/jobs/{parent}/model").content == before
