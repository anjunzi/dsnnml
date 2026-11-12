"""Tiny owned CPU SAC failures/retries; no GPU, pressure or deployment."""

import json

import onnx  # noqa: F401 -- Windows native import order
import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.service.sac_execution import execute_sac
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_sac_designed_training import custom_request
from tests.service.test_sac_simulation import environment, wait


@pytest.mark.parametrize("failure", ["episode", "retry_again", "last_episode", "corrupt", "foreign", "missing", "oversized", "envelope"])
def test_http_owned_episode_retry(tmp_path, monkeypatch, failure):
    original, saves = RunCheckpointStore.save, []

    def persist(store, payload, **kwargs):
        if failure == "foreign" and not saves:
            payload["sac_state"]["context"]["training_id"] = "other-order"
        if failure == "envelope" and not saves:
            kwargs["completed_epoch"] = 2
        path = original(store, payload, **kwargs)
        saves.append((store.run_id, payload["sac_state"]["completed_episode"]))
        if ((failure != "last_episode" and len(saves) == 1)
                or (failure in {"retry_again", "last_episode"} and len(saves) == 2)):
            raise RuntimeError("injected after SAC checkpoint")
        return path

    monkeypatch.setattr(RunCheckpointStore, "save", persist)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("SACAgent", execute_sac))
    app = create_app(jobs_dir=tmp_path / "jobs", runner=DefaultJobRunner(node_runners=registry))
    with TestClient(app) as client:
        response = client.post("/production-orders", json=custom_request(environment(tmp_path / "environment.npz")))
        assert response.status_code == 202, response.text
        first = response.json()["job_id"]
        assert wait(client, first)["status"] == "failed"
        preview = client.get(f"/jobs/{first}/checkpoint-validation")
        assert preview.status_code == 200 and preview.json()["status"] == "files_verified", preview.text
        assert preview.json()["checkpoint_eligibility"] == "not_fully_evaluated"
        source_root = app.state.manager._job_dir(first) / "checkpoints/in_progress"
        if failure == "corrupt":
            next(source_root.glob("*.pt")).write_bytes(b"damaged fixture")
        elif failure == "missing":
            for path in source_root.iterdir():
                path.unlink()
        elif failure == "oversized":
            path = next(source_root.glob("*-resume.json"))
            manifest = json.loads(path.read_text(encoding="utf-8"))
            manifest["size_bytes"] = 65 * 1024 * 1024
            path.write_text(json.dumps(manifest), encoding="utf-8")
        source_bytes = {path.name: path.read_bytes() for path in source_root.iterdir() if path.is_file()}
        response = client.post(f"/jobs/{first}/retry", json={})
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        done = wait(client, job)
        if failure in {"corrupt", "foreign", "missing", "oversized", "envelope"}:
            assert done["status"] == "failed", done
            assert len(saves) == 1
            assert client.get(f"/jobs/{job}/model").status_code == 409
            return
        if failure == "retry_again":
            assert done["status"] == "failed", done
            first = job
            response = client.post(f"/jobs/{job}/retry", json={})
            assert response.status_code == 202, response.text
            job = response.json()["job_id"]
            done = wait(client, job)
        assert done["status"] == "succeeded", done
        assert done["summary"]["resumed_from_episode"] == (2 if failure == "last_episode" else 1)
        assert done["summary"]["resume_source_job_id"] == first
        assert done["summary"]["updates"] == 7
        card = client.get(f"/jobs/{job}/card").json()
        assert card["training"]["resumed_from_episode"] == done["summary"]["resumed_from_episode"]
        # Wait for post-success cleanup, which happens after the durable terminal write.
        future = app.state.manager._futures.get(job)
        if future is not None:
            future.result(timeout=30)
        assert not list((app.state.manager._job_dir(job) / "checkpoints/in_progress").glob("*.pt"))
        assert list(source_root.glob("*.pt")), "failed direct source must remain intact"
        assert source_bytes == {path.name: path.read_bytes() for path in source_root.iterdir() if path.is_file()}
        stage = next((app.state.manager._job_dir(job) / "stages").glob("*.json"))
        assert json.loads(stage.read_text(encoding="utf-8"))["cache_reusable"] is False


def test_real_node_spawn_delivery_failure_recovers_final_episode(tmp_path, monkeypatch):
    app = create_app(jobs_dir=tmp_path / "jobs")
    manager = app.state.manager
    original = manager._apply_acceptance
    deliveries = []

    def finalize(**kwargs):
        deliveries.append(kwargs["summary"])
        if len(deliveries) == 1:
            raise RuntimeError("injected after real SAC worker delivery")
        return original(**kwargs)

    monkeypatch.setattr(manager, "_apply_acceptance", finalize)
    with TestClient(app) as client:
        body = custom_request(environment(tmp_path / "environment.npz"))
        response = client.post("/production-orders", json=body)
        assert response.status_code == 202, response.text
        first = response.json()["job_id"]
        assert wait(client, first)["status"] == "failed"
        assert client.get(f"/jobs/{first}/checkpoint-validation").json()["status"] == "files_verified"
        response = client.post(f"/jobs/{first}/retry", json={})
        assert response.status_code == 202, response.text
        job = response.json()["job_id"]
        done = wait(client, job)
        assert done["status"] == "succeeded", done
        assert done["summary"]["resumed_from_episode"] == 2
        assert done["summary"]["resume_source_job_id"] == first
        assert deliveries[0]["history"] == deliveries[1]["history"]
        assert deliveries[0]["test"] == deliveries[1]["test"]
        assert client.get(f"/jobs/{job}/model").status_code == 200
        # A separate order with the same data/definition must not reuse another order's completed stage.
        response = client.post("/production-orders", json={**body, "name": "independent"})
        assert response.status_code == 202
        independent = wait(client, response.json()["job_id"])
        assert independent["status"] == "succeeded"
        assert independent["summary"]["resumed_from_episode"] == 0
