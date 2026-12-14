"""Durable SAC candidate stop qualification through the existing retry HTTP API."""
import hashlib
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_managed_sac_candidate_lifecycle import inputs
from tests.service.test_restart_stop_fence_api import _storage_fault
from tests.service.test_sac_candidate_restart_fence import _failed_candidate
from tests.service.test_sac_simulation import wait


@pytest.mark.parametrize("family,fault", [
    ("preset", "journal"), ("designed", "journal"),
    pytest.param("preset", "legacy", marks=pytest.mark.skipif(sys.platform != "linux", reason="Linux tree")),
    pytest.param("designed", "receipt", marks=pytest.mark.skipif(sys.platform != "linux", reason="Linux tree")),
])
def test_candidate_retry_without_launch_journal_is_refused_without_backfill(tmp_path, monkeypatch, family, fault):
    jobs, _, source, _ = _failed_candidate(tmp_path, family, monkeypatch)
    body = dict(idempotency_key="missing-stop-proof")
    with TestClient(create_app(jobs_dir=jobs)) as api:
        preview = api.post(f"/jobs/{source}/retry/validate", json=body)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text

    def remove_journal(run):
        if fault != "journal":
            entry, = run["ordinary_launch_authority"]["processes"].values()
            if fault == "legacy":
                del entry["sac_tree"]
            else:
                entry["sac_tree"]["receipt"]["reaped"] += 1
            return
        run.pop("ordinary_launch_authority", None)
        run.pop("ordinary_launch_required", None)

    # Remove evidence only in this synthetic database; never manufacture a
    # replacement positive receipt. The source files are unchanged.
    _storage_fault(jobs, source, remove_journal)
    checkpoint = jobs / source / "checkpoints/in_progress"
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoint.iterdir() if p.is_file()}
    assert original
    observed = None
    for _ in range(2):
        with TestClient(create_app(jobs_dir=jobs)) as api:
            before = api.get("/jobs").json()
            if observed is not None:
                assert before == observed
            observed = before
            preview = api.post(f"/jobs/{source}/retry/validate", json=body)
            assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
            assert preview.json()["issues"][0]["code"] == "RECOVERY_STOP_UNVERIFIED"
            refused = api.post(f"/jobs/{source}/retry", json=body)
            assert refused.status_code == 409 and refused.json()["error"]["code"] == "RECOVERY_STOP_UNVERIFIED"
            assert api.get("/jobs").json() == before
            assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


@pytest.mark.parametrize("family", ["preset", "designed"])
def test_enrolled_candidate_complete_progress_retry_preserves_source_and_replays(tmp_path, monkeypatch, family):
    jobs, _, source, _ = _failed_candidate(tmp_path, family, monkeypatch)
    checkpoint = jobs / source / "checkpoints/in_progress"
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoint.iterdir() if p.is_file()}
    body = dict(idempotency_key="enrolled-complete-progress", reason="recover without training replay")
    with TestClient(create_app(jobs_dir=jobs)) as api:
        source_before = api.get(f"/jobs/{source}").json()
        preview = api.post(f"/jobs/{source}/retry/validate", json=body)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        response = api.post(f"/jobs/{source}/retry", json=body)
        assert response.status_code == 202, response.text
        child = response.json()["job_id"]
        done = wait(api, child)
        assert done["status"] == "succeeded", done
        assert done["summary"]["resumed_from_episode"] == 2
        assert done["summary"]["updates"] == 7
        assert api.get(f"/jobs/{child}/model").status_code == 200
        replay = api.post(f"/jobs/{source}/retry", json=body)
        assert replay.status_code == 202 and replay.json()["job_id"] == child
        assert replay.json()["idempotent_replay"]
        assert api.get(f"/jobs/{source}").json() == source_before
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("target", ["parent", "source"])
def test_candidate_retry_transaction_rechecks_model_parent_and_recovery_source(tmp_path, monkeypatch, family, target):
    jobs, parent, source, _ = _failed_candidate(tmp_path, family, monkeypatch)
    body = dict(idempotency_key="transaction-observation-change")
    fired = []
    original_connect = sqlite3.connect

    class FaultConnection(sqlite3.Connection):
        def execute(self, sql, *args, **kwargs):
            if not fired and sql.strip() == "BEGIN IMMEDIATE":
                fired.append(target)
                run_id = parent if target == "parent" else source
                _storage_fault(jobs, run_id, lambda run: run.update(error="synthetic pre-reservation change"))
            return super().execute(sql, *args, **kwargs)

    def connect(*args, **kwargs):
        kwargs.setdefault("factory", FaultConnection)
        return original_connect(*args, **kwargs)

    with TestClient(create_app(jobs_dir=jobs)) as api:
        before = api.get("/jobs").json()
        with monkeypatch.context() as boundary:
            boundary.setattr(sqlite3, "connect", connect)
            response = api.post(f"/jobs/{source}/retry", json=body)
        assert fired == [target]
        assert response.status_code == 409 and response.json()["error"]["code"] == "SAC_AUTHORITY_CHANGED", response.text
        after = api.get("/jobs").json()
        assert {run["job_id"] for run in after["jobs"]} == {run["job_id"] for run in before["jobs"]}


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="real Linux owner exit and recorded stop observation")
@pytest.mark.parametrize("family", ["preset", "designed"])
def test_recorded_candidate_owner_exit_recovers_completed_progress(tmp_path, family):
    log_path = tmp_path / "owner.log"
    with log_path.open("wb") as log:
        host = subprocess.Popen([sys.executable, "-B", "-m", "tests.service.test_sac_candidate_restart_fence",
                                 str(tmp_path), family, "with-proof"], stdout=log, stderr=log)
        try:
            assert host.wait(timeout=60) == 74, log_path.read_text(errors="replace")
        finally:
            if host.poll() is None:
                host.kill()
                host.wait(timeout=5)
    source = json.loads((tmp_path / "interrupted.json").read_text("utf-8"))["source"]
    jobs = tmp_path / "jobs"
    checkpoint = jobs / source / "checkpoints/in_progress"
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoint.iterdir() if p.is_file()}
    with TestClient(create_app(jobs_dir=jobs)) as api:
        assert api.get(f"/jobs/{source}").json()["status"] == "failed"
        body = dict(idempotency_key="recorded-owner-exit")
        preview = api.post(f"/jobs/{source}/retry/validate", json=body)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        response = api.post(f"/jobs/{source}/retry", json=body)
        assert response.status_code == 202, response.text
        result = wait(api, response.json()["job_id"])
        assert result["status"] == "succeeded", result
        assert result["summary"]["resumed_from_episode"] == 2 and result["summary"]["updates"] == 7
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("fault", ["processes", "binding"])
def test_changed_live_launch_journal_cannot_publish_success_or_qualify_retry(tmp_path, monkeypatch, family, fault):
    training, request = inputs(tmp_path, family)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        parent = api.post("/production-orders", json=training).json()["job_id"]
        assert wait(api, parent)["status"] == "succeeded"
    original_replace = os.replace
    fired = []

    def corrupt_after_stage(src, dst, *args, **kwargs):
        path = Path(dst)
        corrupt = (not fired and path.parent.name == "stages" and path.parent.parent.parent == jobs
                   and path.parent.parent.name != parent
                   and json.loads(Path(src).read_bytes()).get("status") == "succeeded")
        result = original_replace(src, dst, *args, **kwargs)
        if corrupt:
            fired.append(path)
            value = {} if fault == "processes" else "0" * 64
            _storage_fault(jobs, path.parent.parent.name,
                           lambda run: run["ordinary_launch_authority"].update({fault: value}))
        return result

    with TestClient(create_app(jobs_dir=jobs)) as api:
        with monkeypatch.context() as boundary:
            boundary.setattr(os, "replace", corrupt_after_stage)
            created = api.post(f"/jobs/{parent}/sac-candidates", json=request)
            assert created.status_code == 202, created.text
            source = created.json()["job_id"]
            failed = wait(api, source)
        assert fired and failed["status"] == "failed", failed
        assert api.get(f"/jobs/{source}/model").status_code != 200
        saved = {p: p.read_bytes() for p in (jobs / source / "checkpoints/in_progress").iterdir() if p.is_file()}
        body = dict(idempotency_key="corrupt-launch")
        preview = api.post(f"/jobs/{source}/retry/validate", json=body)
        assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
        assert preview.json()["issues"][0]["code"] == "RECOVERY_STOP_UNVERIFIED"
        assert api.post(f"/jobs/{source}/retry", json=body).status_code == 409
        assert all(p.read_bytes() == raw for p, raw in saved.items())


@pytest.mark.parametrize("family", ["preset", "designed"])
def test_recovery_source_change_after_child_result_cannot_publish(tmp_path, monkeypatch, family):
    jobs, _, source, _ = _failed_candidate(tmp_path, family, monkeypatch)
    original_replace = os.replace
    fired = []

    def change_after_result(src, dst, *args, **kwargs):
        path = Path(dst)
        change = (not fired and path.parent.name == "stages" and path.parent.parent.parent == jobs
                  and path.parent.parent.name.startswith("retry-")
                  and json.loads(Path(src).read_bytes()).get("status") == "succeeded")
        result = original_replace(src, dst, *args, **kwargs)
        if change:
            fired.append(path)
            _storage_fault(jobs, source, lambda run: run.update(error="synthetic source changed after child result"))
        return result

    with TestClient(create_app(jobs_dir=jobs)) as api:
        with monkeypatch.context() as boundary:
            boundary.setattr(os, "replace", change_after_result)
            response = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "late-source-change"})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            failed = wait(api, target)
        assert fired and failed["status"] == "failed", failed
        assert "凭据" in failed["error"], failed
        assert api.get(f"/jobs/{target}/model").status_code != 200
