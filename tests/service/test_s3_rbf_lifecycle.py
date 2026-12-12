"""Strict RBF recovery failure windows through the existing HTTP contract."""

import os
import shutil
import sqlite3
from pathlib import Path
from threading import Event

import onnx  # noqa: F401 -- qualified native import order; isort: skip

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_s3_production_inputs import terminal
from tests.service.test_s3_rbf import approved_rbf, fail_final_card
from tests.service.test_s3_rbf_stage import snapshot


def test_rbf_partial_import_failure_retains_files_and_cannot_borrow_ancestor(tmp_path, monkeypatch):
    with approved_rbf(tmp_path) as (request, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = fail_final_card(api, request, monkeypatch)
        before = snapshot(tmp_path / "jobs" / source)
        original = shutil.copyfile
        injected = []

        def failed_copy(src, dst, *args, **kwargs):
            if Path(src).suffix == ".pt":
                injected.append(str(dst))
                raise OSError("synthetic RBF checkpoint import failure")
            return original(src, dst, *args, **kwargs)

        body = {"idempotency_key": "rbf-partial-import"}
        with monkeypatch.context() as patch:
            patch.setattr(shutil, "copyfile", failed_copy)
            response = api.post(f"/jobs/{source}/retry", json=body)
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
        assert injected and result["status"] == "failed", result
        assert "synthetic RBF checkpoint import failure" in result["error"]
        target_root = tmp_path / "jobs" / target
        assert list((target_root / "restored").rglob("base_card.json"))
        assert not any(s["status"] == "succeeded" for s in api.get(f"/jobs/{target}/stages").json())
        assert api.get(f"/jobs/{target}/model").status_code == 409
        partial = snapshot(target_root)
        preview = api.post(f"/jobs/{target}/retry/validate", json={})
        assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
        rejected = api.post(f"/jobs/{target}/retry", json={"idempotency_key": "no-ancestor-borrow"})
        assert rejected.status_code == 409, rejected.text
        assert api.post(f"/jobs/{source}/retry", json=body).json()["job_id"] == target
        assert len(api.get("/jobs").json()["jobs"]) == 2
        assert snapshot(target_root) == partial and snapshot(tmp_path / "jobs" / source) == before


def test_rbf_failed_stage_commit_keeps_copies_but_cannot_authorize_retry(tmp_path, monkeypatch):
    with approved_rbf(tmp_path) as (request, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = fail_final_card(api, request, monkeypatch)
        before = snapshot(tmp_path / "jobs" / source)
        original = os.replace
        injected = []

        def failed_commit(src, dst, *args, **kwargs):
            destination = Path(dst)
            if destination.parent.name == "stages" and destination.parent.parent.name != source and not injected:
                injected.append(str(destination))
                raise OSError("synthetic RBF imported stage commit failure")
            return original(src, dst, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", failed_commit)
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "rbf-stage-commit-failed"})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = terminal(api, target)
        assert injected and result["status"] == "failed", result
        assert "synthetic RBF imported stage commit failure" in result["error"]
        target_root = tmp_path / "jobs" / target
        assert list((target_root / "restored").rglob("model.onnx"))
        assert list((target_root / "restored").rglob("checkpoint.pt"))
        assert not any(s["status"] == "succeeded" for s in api.get(f"/jobs/{target}/stages").json())
        assert api.get(f"/jobs/{target}/model").status_code == 409
        partial = snapshot(target_root)
        preview = api.post(f"/jobs/{target}/retry/validate", json={})
        assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
        rejected = api.post(f"/jobs/{target}/retry", json={"idempotency_key": "no-uncommitted-stage"})
        assert rejected.status_code == 409, rejected.text
        assert len(api.get("/jobs").json()["jobs"]) == 2
        assert snapshot(target_root) == partial and snapshot(tmp_path / "jobs" / source) == before


def test_rbf_delivery_copy_failure_recovers_committed_direct_stage_without_refit(tmp_path, monkeypatch):
    with approved_rbf(tmp_path) as (request, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = fail_final_card(api, request, monkeypatch)
        before = snapshot(tmp_path / "jobs" / source)
        original = shutil.copyfile
        injected = []

        def failed_delivery(src, dst, *args, **kwargs):
            if Path(src).suffix == ".onnx" and "restored" in Path(src).parts and "restored" not in Path(dst).parts:
                injected.append(str(dst))
                raise OSError("synthetic RBF public model copy failure")
            return original(src, dst, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(shutil, "copyfile", failed_delivery)
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "rbf-delivery-copy-failed"})
            assert response.status_code == 202, response.text
            middle = response.json()["job_id"]
            result = terminal(api, middle)
        assert injected and result["status"] == "failed", result
        assert "synthetic RBF public model copy failure" in result["error"]
        stage = api.get(f"/jobs/{middle}/stages").json()[0]
        assert stage["status"] == "succeeded"
        assert api.get(f"/jobs/{middle}/model").status_code == 409
        partial = snapshot(tmp_path / "jobs" / middle)
        response = api.post(f"/jobs/{middle}/retry", json={"idempotency_key": "rbf-delivery-copy-recovered"})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        result = terminal(api, target)
        assert result["status"] == "succeeded" and result["attempt"] == 3, result
        assert result["summary"]["recovery_mode"] == "completed_stage_only"
        assert result["summary"]["resume_source_job_id"] == middle
        restored = api.get(f"/jobs/{target}/stages").json()[0]
        assert restored["cache_origin"]["source_job_id"] == middle
        assert restored["output_artifacts"]["dense_field"]["artifact_id"] == f"{source}:lifter:dense_field"
        for name in ("model", "checkpoint", "report"):
            assert Path(restored["artifacts"][name]).read_bytes() == Path(stage["artifacts"][name]).read_bytes()
        assert not (tmp_path / "jobs" / target / "rbf").exists(), "no new fit artifacts"
        assert snapshot(tmp_path / "jobs" / middle) == partial and snapshot(tmp_path / "jobs" / source) == before


@pytest.mark.parametrize("changed_generation", ["direct", "ancestor"])
def test_rbf_transaction_refuses_stale_source_or_ancestor_observations(tmp_path, monkeypatch, changed_generation):
    from tests.service.test_restart_stop_fence_api import _storage_fault

    with approved_rbf(tmp_path) as (request, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = fail_final_card(api, request, monkeypatch)
        middle = fail_final_card(api, request, monkeypatch, source=source)
        before = {job: snapshot(tmp_path / "jobs" / job) for job in (source, middle)}
        changed = middle if changed_generation == "direct" else source
        original = sqlite3.connect
        injected = []

        class ChangedBeforeTransaction(sqlite3.Connection):
            def execute(self, sql, parameters=()):
                # Storage fault at the real transaction boundary, after the
                # filesystem/numeric observations, not a forged stop receipt.
                if sql.strip().upper() == "BEGIN IMMEDIATE" and not injected:
                    injected.append(changed)
                    _storage_fault(tmp_path / "jobs", changed,
                                   lambda run: run.pop("ordinary_launch_authority"))
                return super().execute(sql, parameters)

        def connection(database, *args, **kwargs):
            if Path(database) == tmp_path / "jobs/control_plane.sqlite3":
                kwargs["factory"] = ChangedBeforeTransaction
            return original(database, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(sqlite3, "connect", connection)
            response = api.post(f"/jobs/{middle}/retry", json={"idempotency_key": "rbf-stale-observation"})
        assert injected and response.status_code == 409, response.text
        assert response.json()["error"]["code"] == "JOB_RETRY_CONFLICT"
        assert len(api.get("/jobs").json()["jobs"]) == 2
        assert all(snapshot(tmp_path / "jobs" / job) == saved for job, saved in before.items())


def test_rbf_http_cancellation_during_import_preserves_source_and_partial_files(tmp_path, monkeypatch):
    with approved_rbf(tmp_path) as (request, inputs, _), TestClient(create_app(
            jobs_dir=tmp_path / "jobs", s3_inputs=inputs)) as api:
        source = fail_final_card(api, request, monkeypatch)
        before = snapshot(tmp_path / "jobs" / source)
        original = shutil.copyfile
        copying, release = Event(), Event()

        def held_copy(src, dst, *args, **kwargs):
            result = original(src, dst, *args, **kwargs)
            if Path(src).suffix == ".pt":
                copying.set()
                if not release.wait(10):
                    raise AssertionError("HTTP cancellation did not release synthetic copy")
            return result

        with monkeypatch.context() as patch:
            patch.setattr(shutil, "copyfile", held_copy)
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "rbf-import-cancel"})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            try:
                assert copying.wait(20), "recovery did not reach checkpoint copying"
                canceled = api.post(f"/jobs/{target}/cancel", json={"reason": "synthetic import cancellation"})
                assert canceled.status_code == 200, canceled.text
            finally:
                release.set()
            result = terminal(api, target)
        assert result["status"] == "canceled", result
        target_root = tmp_path / "jobs" / target
        assert list((target_root / "restored").rglob("base_card.json"))
        assert not any(s["status"] == "succeeded" for s in api.get(f"/jobs/{target}/stages").json())
        assert api.get(f"/jobs/{target}/model").status_code == 409
        partial = snapshot(target_root)
        assert api.post(f"/jobs/{target}/retry", json={"idempotency_key": "no-canceled-borrow"}).status_code == 409
        assert len(api.get("/jobs").json()["jobs"]) == 2
        assert snapshot(target_root) == partial and snapshot(tmp_path / "jobs" / source) == before
