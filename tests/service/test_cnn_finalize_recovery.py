"""CNN epoch ownership extends through export and authoritative Run commit."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import torch  # noqa: F401 -- preserve native import order before ONNX helpers
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.stage_manifest import StageManifestStore
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_cnn_api import _dataset, _request, _wait
from tests.service.test_cnn_resume_api import _epoch_manifests, _inline_runner, _submit


@pytest.mark.parametrize("failure", ["export", "stage_manifest", "acceptance_card", "run_commit"])
def test_failed_cnn_delivery_retains_final_epoch_and_retry_skips_training(
    tmp_path, monkeypatch, failure,
):
    path = tmp_path / "grids.npz"
    _dataset(path)
    jobs = tmp_path / "jobs"
    triggered = []
    from dsnnml.service.runner import DefaultJobRunner
    from tests.service.ordinary_failure_boundary import runner

    real_stage_write = StageManifestStore._write
    real_card_write = Path.write_text
    real_upsert = ProductionOrderRepository.upsert_run

    def stage_write(store, target, manifest):
        if failure == "stage_manifest" and manifest.get("status") == "succeeded" and not triggered:
            triggered.append(failure)
            raise OSError("injected CNN stage finalization failure")
        return real_stage_write(store, target, manifest)

    def card_write(target, value, *args, **kwargs):
        if failure == "acceptance_card" and target.name == "card.json" and not triggered:
            if "acceptance" in json.loads(value):
                triggered.append(failure)
                raise OSError("injected CNN acceptance card finalization failure")
        return real_card_write(target, value, *args, **kwargs)

    def upsert(repository, info):
        if failure == "run_commit" and info["status"] == "succeeded" and not triggered:
            triggered.append(failure)
            raise OSError("injected CNN authoritative Run finalization failure")
        return real_upsert(repository, info)

    with monkeypatch.context() as patch:
        patch.setattr(StageManifestStore, "_write", stage_write)
        patch.setattr(Path, "write_text", card_write)
        patch.setattr(ProductionOrderRepository, "upsert_run", upsert)
        # Export fails inside the real owned node; host persistence failures
        # remain at their original boundary after that node has stopped.
        app = create_app(jobs_dir=jobs, runner=runner("cnn_export") if failure == "export" else DefaultJobRunner())
        with TestClient(app) as client:
            source_id = _submit(client, _request(path))
            source = _wait(client, source_id)
            app.state.manager.shutdown(wait=True)
            assert triggered == ([] if failure == "export" else [failure])
            assert source["status"] == "failed", source
            expected_error = "strict retry fixture export failure" if failure == "export" else "finalization failure"
            assert expected_error in source["error"]
            manifests = _epoch_manifests(jobs, source_id)
            assert len(manifests) == 1
            manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
            assert manifest["completed_epoch"] == 2
            assert (manifests[0].parent / manifest["checkpoint_file"]).exists()
            assert CheckpointIndex(jobs).epoch_count() == 1
            assert client.get(f"/jobs/{source_id}/model").status_code == 409

    app = create_app(jobs_dir=jobs)
    with TestClient(app) as client:
        preview = client.post(f"/jobs/{source_id}/retry/validate", json={})
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        assert "ordinary_recorded_processes_stopped" in preview.json()["checked"]
        response = client.post(f"/jobs/{source_id}/retry", json={"reason": "storage restored"})
        assert response.status_code == 202, response.text
        target_id = response.json()["job_id"]
        target = _wait(client, target_id)
        app.state.manager.shutdown(wait=True)
        assert target["status"] == "succeeded", target.get("error")
        assert target["summary"]["resumed_from_epoch"] == 2
        assert target["summary"]["resume_source_job_id"] == source_id
        assert not [
            event for event in client.get(f"/jobs/{target_id}/events").json()
            if event["event"] == "epoch"
        ]
        assert client.get(f"/jobs/{target_id}/model").status_code == 200
        assert not _epoch_manifests(jobs, target_id)
        assert len(_epoch_manifests(jobs, source_id)) == 1


def test_cnn_epoch_cleanup_follows_authoritative_success_commit(tmp_path, monkeypatch):
    path = tmp_path / "grids.npz"
    _dataset(path)
    jobs = tmp_path / "jobs"
    persisted = []
    real_upsert = ProductionOrderRepository.upsert_run

    def inspect_success(repository, info):
        if info["status"] == "succeeded":
            assert len(_epoch_manifests(jobs, info["job_id"])) == 1
            assert CheckpointIndex(jobs).epoch_count() == 1
            persisted.append(info["job_id"])
        return real_upsert(repository, info)

    monkeypatch.setattr(ProductionOrderRepository, "upsert_run", inspect_success)
    app = create_app(jobs_dir=jobs, runner=_inline_runner())
    with TestClient(app) as client:
        run_id = _submit(client, _request(path))
        result = _wait(client, run_id)
        app.state.manager.shutdown(wait=True)
        assert result["status"] == "succeeded", result.get("error")
        assert persisted == [run_id]
        assert not _epoch_manifests(jobs, run_id)
        assert CheckpointIndex(jobs).epoch_count() == 0
        assert ProductionOrderRepository(jobs).get_run(run_id)["status"] == "succeeded"


def test_cnn_checkpoint_cleanup_failure_cannot_reverse_committed_success(
    tmp_path, monkeypatch, caplog,
):
    path = tmp_path / "grids.npz"
    _dataset(path)
    jobs = tmp_path / "jobs"
    cleared_after_success = []
    real_clear = RunCheckpointStore.clear

    def fail_cleanup(store, *, access_guard=None):
        if store.component == "CNNFieldEncoder":
            info = ProductionOrderRepository(jobs).get_run(store.run_id)
            cleared_after_success.append(info["status"])
            raise OSError("injected CNN checkpoint cleanup failure")
        return real_clear(store, access_guard=access_guard)

    monkeypatch.setattr(RunCheckpointStore, "clear", fail_cleanup)
    app = create_app(jobs_dir=jobs, runner=_inline_runner())
    with TestClient(app) as client:
        run_id = _submit(client, _request(path))
        result = _wait(client, run_id)
        app.state.manager.shutdown(wait=True)
        assert result["status"] == "succeeded", result.get("error")
        assert cleared_after_success == ["succeeded"]
        assert client.get(f"/jobs/{run_id}/model").status_code == 200
        assert len(_epoch_manifests(jobs, run_id)) == 1
        assert CheckpointIndex(jobs).epoch_count() == 1
        assert ProductionOrderRepository(jobs).get_run(run_id)["status"] == "succeeded"
    assert "checkpoint cleanup failure" in caplog.text


def test_cnn_delivery_only_retries_own_each_epoch_and_keep_failed_sources(tmp_path, monkeypatch):
    path = tmp_path / "grids.npz"
    _dataset(path)
    jobs = tmp_path / "jobs"
    failed_runs = []
    real_stage_write = StageManifestStore._write

    def fail_twice(store, target, manifest):
        if manifest.get("status") == "succeeded" and len(failed_runs) < 2:
            failed_runs.append(target.parent.parent.name)
            raise OSError("injected CNN delivery-only finalization failure")
        return real_stage_write(store, target, manifest)

    monkeypatch.setattr(StageManifestStore, "_write", fail_twice)
    app = create_app(jobs_dir=jobs, runner=_inline_runner())
    with TestClient(app) as client:
        source_id = _submit(client, _request(path))
        assert _wait(client, source_id)["status"] == "failed"
        response = client.post(f"/jobs/{source_id}/retry", json={"reason": "retry delivery"})
        assert response.status_code == 202, response.text
        middle_id = response.json()["job_id"]
        assert _wait(client, middle_id)["status"] == "failed"
        manifests = _epoch_manifests(jobs, middle_id)
        assert len(manifests) == 1
        assert json.loads(manifests[0].read_text(encoding="utf-8"))["completed_epoch"] == 2
        assert not [
            event for event in client.get(f"/jobs/{middle_id}/events").json()
            if event["event"] == "epoch"
        ]
        response = client.post(f"/jobs/{middle_id}/retry", json={"reason": "storage restored"})
        assert response.status_code == 202, response.text
        final_id = response.json()["job_id"]
        final = _wait(client, final_id)
        app.state.manager.shutdown(wait=True)
        assert final["status"] == "succeeded", final.get("error")
        assert final["summary"]["resumed_from_epoch"] == 2
        assert final["summary"]["resume_source_job_id"] == middle_id
        assert not _epoch_manifests(jobs, final_id)
        assert len(_epoch_manifests(jobs, source_id)) == 1
        assert len(_epoch_manifests(jobs, middle_id)) == 1
        assert CheckpointIndex(jobs).epoch_count() == 2


@pytest.mark.parametrize("unrelated_component", [
    "FieldSurrogate", "TransformerAnomalyDetector", "CNNFieldEncoder",
])
def test_cnn_success_cleanup_keeps_unrelated_component_epochs(
    tmp_path, monkeypatch, unrelated_component,
):
    path = tmp_path / "grids.npz"
    _dataset(path)
    jobs = tmp_path / "jobs"
    unrelated = []
    real_upsert = ProductionOrderRepository.upsert_run

    def seed_unrelated(repository, info):
        if info["status"] == "succeeded":
            store = RunCheckpointStore(
                jobs / info["job_id"] / "checkpoints" / "in_progress",
                component=unrelated_component, node_id="unrelated",
                execution_fingerprint="a" * 64, run_id=info["job_id"],
                checkpoint_index=CheckpointIndex(jobs),
            )
            store.save({"untouched": True}, completed_epoch=1)
            unrelated.append(store.manifest_path)
        return real_upsert(repository, info)

    monkeypatch.setattr(ProductionOrderRepository, "upsert_run", seed_unrelated)
    app = create_app(jobs_dir=jobs, runner=_inline_runner())
    with TestClient(app) as client:
        run_id = _submit(client, _request(path))
        result = _wait(client, run_id)
        app.state.manager.shutdown(wait=True)
        assert result["status"] == "succeeded", result.get("error")
        assert _epoch_manifests(jobs, run_id) == unrelated
        assert CheckpointIndex(jobs).epoch_count() == 1
        manifest = json.loads(unrelated[0].read_text(encoding="utf-8"))
        assert (unrelated[0].parent / manifest["checkpoint_file"]).exists()
