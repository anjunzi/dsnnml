"""Controlled failures exercise direct-source joint epoch ownership."""

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.joint_execution import execute_joint_temporal
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_joint_temporal import request, source, wait


@pytest.mark.parametrize("failure", ["epoch", "retry_again", "corrupt", "foreign"])
def test_joint_epoch_owned_retry(tmp_path, monkeypatch, failure):
    from dsnnml.models.reduction import PODReducer

    save, pod_fit = RunCheckpointStore.save, PODReducer.fit
    saves, fits = [], []

    def fitted(*args, **kwargs):
        fits.append(True)
        return pod_fit(*args, **kwargs)

    def persist(store, payload, **kwargs):
        if failure == "foreign" and not saves:
            payload["joint_state"]["context"]["training_id"] = "other-order"
        path = save(store, payload, **kwargs)
        saves.append(store.run_id)
        if len(saves) == 1 or (failure == "retry_again" and len(saves) == 2):
            raise RuntimeError("injected post-checkpoint joint failure")
        return path

    monkeypatch.setattr(PODReducer, "fit", fitted)
    monkeypatch.setattr(RunCheckpointStore, "save", persist)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("JointTemporalField", execute_joint_temporal))
    with TestClient(create_app(jobs_dir=tmp_path / "jobs", runner=DefaultJobRunner(node_runners=registry))) as client:
        result = client.post("/production-orders", json=request(source(tmp_path)))
        assert result.status_code == 202, result.text
        first = result.json()["job_id"]
        assert wait(client, first)["status"] == "failed"
        preview = client.get(f"/jobs/{first}/checkpoint-validation")
        assert preview.status_code == 200, preview.text
        assert preview.json()["status"] == "files_verified"
        assert preview.json()["checkpoint_eligibility"] == "not_fully_evaluated"
        if failure == "corrupt":
            path = next((tmp_path / "jobs" / first / "checkpoints/in_progress").glob("*.pt"))
            path.write_bytes(b"damaged")
        result = client.post(f"/jobs/{first}/retry", json={})
        assert result.status_code == 202, result.text
        job = result.json()["job_id"]
        info = wait(client, job)
        if failure in {"corrupt", "foreign"}:
            assert info["status"] == "failed"
            assert len(fits) == 1
            assert client.get(f"/jobs/{job}/model").status_code == 409
            return
        if failure == "retry_again":
            assert info["status"] == "failed"
            first = job
            result = client.post(f"/jobs/{job}/retry", json={})
            assert result.status_code == 202, result.text
            job = result.json()["job_id"]
            info = wait(client, job)
        assert info["status"] == "succeeded", info.get("error")
        assert info["summary"]["resumed_from_epoch"] == 1
        assert info["summary"]["resume_source_job_id"] == first
        card = client.get(f"/jobs/{job}/card").json()
        assert card["training"]["resumed_from_epoch"] == 1
        assert len(fits) == 1
