"""Anomaly epochs remain recoverable until the service commits Run success."""

from __future__ import annotations

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.service.order_repository import ProductionOrderRepository
from dsnnml.service.stage_manifest import StageManifestStore
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_anomaly_api import _dataset, _request, _wait
from tests.service.test_anomaly_resume_api import _inline_runner, _submit


def _native_snapshot_fault(context):
    from dsnnml.service.runner import build_production_node_runner

    original = os.replace

    def fail(source, destination, *args, **kwargs):
        if Path(destination).name == "transformer_anomaly.pt":
            raise OSError("injected native snapshot finalization failure")
        return original(source, destination, *args, **kwargs)

    os.replace = fail
    try:
        return build_production_node_runner(context.component).run(context)
    finally:
        os.replace = original


def _native_snapshot_registry(component):
    from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry

    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner(component, _native_snapshot_fault))
    return registry


def _snapshot_failure_runner():
    from dsnnml.service.node_execution_backend import (
        NodeExecutionBackendRegistry,
        NodeProcessExecutionBackend,
    )
    from dsnnml.service.runner import DefaultJobRunner

    backends = NodeExecutionBackendRegistry()
    backends.register(NodeProcessExecutionBackend(_native_snapshot_registry))
    return DefaultJobRunner(execution_backends=backends)


def _epoch_manifests(jobs, run_id):
    return list((jobs / run_id / "checkpoints" / "in_progress").glob("*-resume.json"))


@pytest.mark.parametrize("failure", ["stage_manifest", "acceptance_card", "run_commit", "native_snapshot"])
def test_finalization_failure_preserves_final_epoch_and_retry_rebuilds_delivery(
    tmp_path,
    monkeypatch,
    failure,
):
    path = tmp_path / "anomaly.npz"
    _dataset(path)
    request = _request(path)
    jobs = tmp_path / "jobs"
    triggered = []
    real_stage_write = StageManifestStore._write
    real_path_write = Path.write_text
    real_upsert = ProductionOrderRepository.upsert_run
    from dsnnml.service.runner import DefaultJobRunner

    def stage_write(store, target, manifest):
        if failure == "stage_manifest" and manifest.get("status") == "succeeded" and not triggered:
            triggered.append(failure)
            raise OSError("injected stage manifest finalization failure")
        return real_stage_write(store, target, manifest)

    def card_write(target, value, *args, **kwargs):
        if failure == "acceptance_card" and target.name == "card.json" and not triggered:
            card = json.loads(value)
            if "acceptance" in card:
                triggered.append(failure)
                raise OSError("injected acceptance card finalization failure")
        return real_path_write(target, value, *args, **kwargs)

    def upsert(repository, info):
        if failure == "run_commit" and info["status"] == "succeeded" and not triggered:
            triggered.append(failure)
            raise OSError("injected authoritative Run finalization failure")
        return real_upsert(repository, info)

    with monkeypatch.context() as patch:
        patch.setattr(StageManifestStore, "_write", stage_write)
        patch.setattr(Path, "write_text", card_write)
        patch.setattr(ProductionOrderRepository, "upsert_run", upsert)
        app = create_app(jobs_dir=jobs, runner=_snapshot_failure_runner() if failure == "native_snapshot" else DefaultJobRunner())
        with TestClient(app) as client:
            source_id = _submit(client, request)
            source = _wait(client, source_id)
            app.state.manager.shutdown(wait=True)
            assert triggered == ([] if failure == "native_snapshot" else [failure])
            assert source["status"] == "failed", source
            assert "finalization failure" in source["error"]
            manifests = _epoch_manifests(jobs, source_id)
            assert len(manifests) == 1
            checkpoint = json.loads(manifests[0].read_text(encoding="utf-8"))
            assert checkpoint["completed_epoch"] == 2
            assert (manifests[0].parent / checkpoint["checkpoint_file"]).exists()
            assert CheckpointIndex(jobs).epoch_count() == 1
            assert client.get(f"/jobs/{source_id}/model").status_code == 409

    app = create_app(jobs_dir=jobs)
    with TestClient(app) as client:
        response = client.post(f"/jobs/{source_id}/retry", json={"reason": "storage restored"})
        assert response.status_code == 202, response.text
        target_id = response.json()["job_id"]
        target = _wait(client, target_id)
        app.state.manager.shutdown(wait=True)
        assert target["status"] == "succeeded", target.get("error")
        assert target["summary"]["resumed_from_epoch"] == 2
        assert target["summary"]["resume_source_job_id"] == source_id
        events = client.get(f"/jobs/{target_id}/events").json()
        assert not [item for item in events if item["event"] == "epoch"]
        assert client.get(f"/jobs/{target_id}/model").status_code == 200
        assert not _epoch_manifests(jobs, target_id)
        # Success must not delete a different, failed Run's recovery source.
        assert len(_epoch_manifests(jobs, source_id)) == 1


def test_epoch_cleanup_occurs_only_after_authoritative_success_commit(tmp_path, monkeypatch):
    path = tmp_path / "anomaly.npz"
    _dataset(path)
    jobs = tmp_path / "jobs"
    persisted = []
    real_upsert = ProductionOrderRepository.upsert_run

    def inspect_success_commit(repository, info):
        if info["status"] == "succeeded":
            assert len(_epoch_manifests(jobs, info["job_id"])) == 1
            assert CheckpointIndex(jobs).epoch_count() == 1
            persisted.append(info["job_id"])
        return real_upsert(repository, info)

    monkeypatch.setattr(ProductionOrderRepository, "upsert_run", inspect_success_commit)
    app = create_app(jobs_dir=jobs, runner=_inline_runner())
    with TestClient(app) as client:
        run_id = _submit(client, _request(path))
        info = _wait(client, run_id)
        app.state.manager.shutdown(wait=True)
        assert info["status"] == "succeeded", info.get("error")
        assert persisted == [run_id]
        assert not _epoch_manifests(jobs, run_id)
        assert CheckpointIndex(jobs).epoch_count() == 0
        assert ProductionOrderRepository(jobs).get_run(run_id)["status"] == "succeeded"


def test_checkpoint_cleanup_failure_cannot_reverse_committed_success(tmp_path, monkeypatch, caplog):
    path = tmp_path / "anomaly.npz"
    _dataset(path)
    jobs = tmp_path / "jobs"
    cleared_after_success = []
    real_clear = RunCheckpointStore.clear

    def fail_cleanup(store, *, access_guard=None):
        if store.component == "TransformerAnomalyDetector":
            info = ProductionOrderRepository(jobs).get_run(store.run_id)
            cleared_after_success.append(info["status"])
            raise OSError("injected checkpoint cleanup failure")
        return real_clear(store, access_guard=access_guard)

    monkeypatch.setattr(RunCheckpointStore, "clear", fail_cleanup)
    app = create_app(jobs_dir=jobs, runner=_inline_runner())
    with TestClient(app) as client:
        run_id = _submit(client, _request(path))
        info = _wait(client, run_id)
        app.state.manager.shutdown(wait=True)
        assert info["status"] == "succeeded", info.get("error")
        assert cleared_after_success == ["succeeded"]
        assert client.get(f"/jobs/{run_id}/model").status_code == 200
        assert len(_epoch_manifests(jobs, run_id)) == 1
        assert CheckpointIndex(jobs).epoch_count() == 1
        assert ProductionOrderRepository(jobs).get_run(run_id)["status"] == "succeeded"
    assert "checkpoint cleanup failure" in caplog.text


def test_delivery_only_retry_persists_its_own_epoch_before_another_finalization_failure(
    tmp_path,
    monkeypatch,
):
    path = tmp_path / "anomaly.npz"
    _dataset(path)
    jobs = tmp_path / "jobs"
    failed_runs = []
    real_stage_write = StageManifestStore._write

    def fail_two_stage_commits(store, target, manifest):
        if manifest.get("status") == "succeeded" and len(failed_runs) < 2:
            failed_runs.append(target.parent.parent.name)
            raise OSError("injected delivery-only finalization failure")
        return real_stage_write(store, target, manifest)

    monkeypatch.setattr(StageManifestStore, "_write", fail_two_stage_commits)
    app = create_app(jobs_dir=jobs, runner=_inline_runner())
    with TestClient(app) as client:
        source_id = _submit(client, _request(path))
        assert _wait(client, source_id)["status"] == "failed"
        response = client.post(f"/jobs/{source_id}/retry", json={"reason": "retry delivery"})
        assert response.status_code == 202, response.text
        middle_id = response.json()["job_id"]
        assert _wait(client, middle_id)["status"] == "failed"
        middle_manifests = _epoch_manifests(jobs, middle_id)
        assert len(middle_manifests) == 1
        manifest = json.loads(middle_manifests[0].read_text(encoding="utf-8"))
        assert manifest["completed_epoch"] == 2
        assert not [
            item
            for item in client.get(f"/jobs/{middle_id}/events").json()
            if item["event"] == "epoch"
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
        # Strict retries keep direct progress but do not register global fallback
        # pointers. Only the original ordinary Run is indexed in this session.
        assert CheckpointIndex(jobs).epoch_count() == 1
        assert not [
            item
            for item in client.get(f"/jobs/{final_id}/events").json()
            if item["event"] == "epoch"
        ]
        assert client.get(f"/jobs/{final_id}/model").status_code == 200


def test_success_cleanup_leaves_other_component_epochs_untouched(tmp_path, monkeypatch):
    path = tmp_path / "anomaly.npz"
    _dataset(path)
    jobs = tmp_path / "jobs"
    other_manifests = []
    real_upsert = ProductionOrderRepository.upsert_run

    def seed_unrelated_component(repository, info):
        if info["status"] == "succeeded":
            store = RunCheckpointStore(
                jobs / info["job_id"] / "checkpoints" / "in_progress",
                component="FieldSurrogate",
                node_id="surrogate",
                execution_fingerprint="a" * 64,
                run_id=info["job_id"],
                checkpoint_index=CheckpointIndex(jobs),
            )
            store.save({"untouched": True}, completed_epoch=1)
            other_manifests.append(store.manifest_path)
        return real_upsert(repository, info)

    monkeypatch.setattr(ProductionOrderRepository, "upsert_run", seed_unrelated_component)
    app = create_app(jobs_dir=jobs, runner=_inline_runner())
    with TestClient(app) as client:
        run_id = _submit(client, _request(path))
        info = _wait(client, run_id)
        app.state.manager.shutdown(wait=True)
        assert info["status"] == "succeeded", info.get("error")
        assert _epoch_manifests(jobs, run_id) == other_manifests
        assert CheckpointIndex(jobs).epoch_count() == 1
        manifest = json.loads(other_manifests[0].read_text(encoding="utf-8"))
        assert (other_manifests[0].parent / manifest["checkpoint_file"]).exists()
