"""Tiny CPU failure boundaries; all mutations are pytest-owned temporary data."""

import hashlib
import json

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from dsnnml.training.logger import TrainingLogger
from tests.service.test_cnn_api import _wait
from tests.service.test_lstm_pinn_candidate_api import body, request
from tests.service.test_lstm_snapshot_api import _submit


@pytest.mark.parametrize("mutation", ["corrupt", "missing", "fingerprint", "state", "data", "parent_recipe"])
def test_corrupt_physics_retry_never_restarts_training(tmp_path, monkeypatch, mutation):
    jobs = tmp_path / "jobs"
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    with TestClient(create_app(jobs_dir=jobs, runner=runner)) as client:
        parent, _ = _submit(client, request(tmp_path))
        original = TrainingLogger.epoch

        def fail(self, record):
            if record["epoch"] == 2:
                raise RuntimeError("injected after saved epoch")
            return original(self, record)

        monkeypatch.setattr(TrainingLogger, "epoch", fail)
        response = client.post(f"/jobs/{parent}/candidates", json=body(tmp_path))
        assert response.status_code == 202, response.text
        failed = response.json()["job_id"]
        assert _wait(client, failed)["status"] == "failed"
        monkeypatch.setattr(TrainingLogger, "epoch", original)
        manifests = list((jobs / failed / "checkpoints/in_progress").glob("*.json"))
        assert len(manifests) == 1
        manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
        checkpoint = manifests[0].parent / manifest["checkpoint_file"]
        if mutation == "corrupt":
            checkpoint.write_bytes(b"injected invalid checkpoint")
        elif mutation == "missing":
            checkpoint.rename(checkpoint.with_suffix(".missing"))
        elif mutation == "fingerprint":
            manifest["execution_fingerprint"] = "0" * 64
            manifests[0].write_text(json.dumps(manifest), encoding="utf-8")
        elif mutation in {"state", "data"}:
            payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
            if mutation == "state":
                payload["history"] = []
            else:
                payload["data_fingerprint"] = {"kind": "lstm-window-tensors-v1", "sha256": "0" * 64}
            torch.save(payload, checkpoint)
            manifest.update(size_bytes=checkpoint.stat().st_size, sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
            manifests[0].write_text(json.dumps(manifest), encoding="utf-8")
        else:
            order_path = jobs / parent / "order.json"
            order = json.loads(order_path.read_text(encoding="utf-8"))
            order["recipe_snapshot"]["nodes"][0]["parameters"]["lambda_pde"] = .2
            order_path.write_text(json.dumps(order), encoding="utf-8")
        steps = []
        step = torch.optim.AdamW.step

        def track(optimizer, *args, **kwargs):
            steps.append(1)
            return step(optimizer, *args, **kwargs)

        monkeypatch.setattr(torch.optim.AdamW, "step", track)
        retried = client.post(f"/jobs/{failed}/retry", json={"reason": "retry corrupted checkpoint"})
        assert retried.status_code == 202, retried.text
        result = _wait(client, retried.json()["job_id"])
        assert result["status"] == "failed", {
            "resume_status": result.get("summary", {}).get("resume_status"),
            "resumed_from_epoch": result.get("summary", {}).get("resumed_from_epoch"),
            "optimizer_steps": len(steps),
        }
        assert not steps
        assert client.get(f"/jobs/{retried.json()['job_id']}/model").status_code == 409


def test_http_cpu_and_rule_guards_do_not_queue_jobs(tmp_path, monkeypatch):
    from dsnnml.service.compute_device import ComputeDeviceRuntime

    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=runner)) as client:
        raw = request(tmp_path)
        parent, _ = _submit(client, raw)
        candidate = body(tmp_path)
        for device in ("gpu", "cuda:0", "auto"):
            candidate["device"] = device
            report = client.post(f"/jobs/{parent}/candidates/validate", json=candidate)
            assert report.status_code == 200, report.text
            assert not report.json()["eligible"]
            assert report.json()["issues"][0]["code"] == "COMPUTE_DEVICE_UNSUPPORTED"
        with monkeypatch.context() as patches:
            patches.setattr(ComputeDeviceRuntime, "resolve", lambda *args: pytest.fail("unexpected device probe"))
            for device in ("gpu", "cuda:0", "auto"):
                candidate["device"] = device
                response = client.post(f"/jobs/{parent}/candidates", json=candidate)
                assert response.status_code == 422, response.text
        raw["recipe_snapshot"]["nodes"][1]["parameters"]["incremental"] = {
            "parent_job_id": parent, "checkpoint_sha256": "a" * 64,
            "model_sha256": "b" * 64, "reason": "invalid rules"}
        for equations in (["mass_conservation"], ["unknown"], ["sfc_consistency"]):
            raw["recipe_snapshot"]["nodes"][0]["parameters"]["equations"] = equations
            response = client.post("/production-orders", json=raw)
            assert response.status_code == 422, response.text
        assert len(client.get("/jobs").json()["jobs"]) == 1
