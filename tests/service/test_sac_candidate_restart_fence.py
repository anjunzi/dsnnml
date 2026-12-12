"""Real SAC candidate owner exit must not turn files into stop authority."""
import hashlib
import json
import os
import subprocess
import sys
from pathlib import Path
from threading import Event

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_managed_sac_candidate_lifecycle import inputs
from tests.service.test_restart_stop_fence_api import _storage_fault
from tests.service.test_sac_simulation import wait


def _host(root, family, *, without_proof=True):
    root = Path(root)
    training, request = inputs(root, family)
    jobs = root / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        created = api.post("/production-orders", json=training)
        assert created.status_code == 202, created.text
        parent = created.json()["job_id"]
        assert wait(api, parent)["status"] == "succeeded"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        original = os.replace

        def exit_after_stage(src, dst, *args, **kwargs):
            path = Path(dst)
            stop = (path.parent.name == "stages" and path.parent.parent.parent == jobs
                    and path.parent.parent.name != parent
                    and json.loads(Path(src).read_bytes()).get("status") == "succeeded")
            result = original(src, dst, *args, **kwargs)
            if stop:
                # NodeProcessExecutor has joined its numerical child before
                # publishing success. The service Run is still running here.
                (root / "interrupted.json").write_text(json.dumps(dict(
                    parent=parent, source=path.parent.parent.name)), encoding="utf-8")
                if without_proof:
                    # New candidates now enroll before spawn. Keep this old
                    # negative scenario genuinely unproven, not a qualified
                    # owner exit: only this synthetic source loses its journal.
                    _storage_fault(jobs, path.parent.parent.name,
                                   lambda run: run.pop("ordinary_launch_authority", None))
                os._exit(74)
            return result

        os.replace = exit_after_stage
        response = api.post(f"/jobs/{parent}/sac-candidates", json=request)
        assert response.status_code == 202, response.text
        wait(api, response.json()["job_id"])
        raise AssertionError("synthetic process exit was not reached")


@pytest.mark.skipif(not sys.platform.startswith("linux"), reason="bounded real Linux owner exit")
@pytest.mark.parametrize("family", ["preset", "designed"])
def test_candidate_owner_exit_refuses_retry_without_fabricated_stop_proof(tmp_path, family):
    log_path = tmp_path / "owner.log"
    with log_path.open("wb") as log:
        host = subprocess.Popen([sys.executable, "-B", "-m", "tests.service.test_sac_candidate_restart_fence",
                                 str(tmp_path), family],
                                stdout=log, stderr=log)
        try:
            assert host.wait(timeout=60) == 74, log_path.read_text(errors="replace")
        finally:
            if host.poll() is None:
                host.kill()
                host.wait(timeout=5)
    source = json.loads((tmp_path / "interrupted.json").read_text("utf-8"))["source"]
    jobs = tmp_path / "jobs"
    checkpoints = jobs / source / "checkpoints/in_progress"
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in checkpoints.iterdir() if p.is_file()}
    assert any(p.suffix == ".pt" for p in original) and any(p.suffix == ".json" for p in original)
    for key in ("first-owner-restart", "second-owner-restart"):
        with TestClient(create_app(jobs_dir=jobs)) as api:
            source_status = api.get(f"/jobs/{source}").json()
            assert source_status["status"] == "failed"
            assert "服务重启前被中断" in source_status["error"]
            before = api.get("/jobs").json()
            body = dict(idempotency_key=key, reason="synthetic owner exit must remain fenced")
            preview = api.post(f"/jobs/{source}/retry/validate", json=body)
            assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
            assert preview.json()["issues"][0]["code"] == "RECOVERY_STOP_UNVERIFIED"
            refused = api.post(f"/jobs/{source}/retry", json=body)
            assert refused.status_code == 409, refused.text
            assert refused.json()["error"]["code"] == "RECOVERY_STOP_UNVERIFIED"
            assert api.get("/jobs").json() == before
            assert api.get(f"/jobs/{source}").json() == source_status
            assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


def _failed_candidate(root, family, monkeypatch):
    training, request = inputs(root, family)
    jobs = root / "jobs"
    with TestClient(create_app(jobs_dir=jobs)) as api:
        created = api.post("/production-orders", json=training)
        assert created.status_code == 202, created.text
        parent = created.json()["job_id"]
        assert wait(api, parent)["status"] == "succeeded"
        original = os.replace
        faults = []

        def fail_stage(src, dst, *args, **kwargs):
            path = Path(dst)
            fail = (path.parent.name == "stages" and path.parent.parent.parent == jobs
                    and path.parent.parent.name != parent
                    and json.loads(Path(src).read_bytes()).get("status") == "succeeded")
            result = original(src, dst, *args, **kwargs)
            if fail:
                faults.append(path)
                raise OSError("synthetic post-training stage filesystem failure")
            return result

        with monkeypatch.context() as fault:
            fault.setattr(os, "replace", fail_stage)
            response = api.post(f"/jobs/{parent}/sac-candidates", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            assert wait(api, source)["status"] == "failed"
        assert len(faults) == 1
    return jobs, parent, source, request


@pytest.mark.parametrize("family", ["preset", "designed"])
def test_stop_fence_after_queue_admission_refuses_before_candidate_recovery(tmp_path, monkeypatch, family):
    jobs, parent, source, request = _failed_candidate(tmp_path, family, monkeypatch)
    ready, release = Event(), Event()
    original_replace = os.replace
    held = []

    def hold_stage(src, dst, *args, **kwargs):
        path = Path(dst)
        hold = (not held and path.parent.name == "stages" and path.parent.parent.parent == jobs
                and path.parent.parent.name not in {parent, source}
                and json.loads(Path(src).read_bytes()).get("status") == "succeeded")
        result = original_replace(src, dst, *args, **kwargs)
        if hold:
            held.append(path)
            ready.set()
            assert release.wait(40), "synthetic stage barrier was not released"
        return result

    with TestClient(create_app(jobs_dir=jobs)) as api:
        retry = dict(idempotency_key="fence-after-queue", reason="stop proof changed while queued")
        preview = api.post(f"/jobs/{source}/retry/validate", json=retry)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        with monkeypatch.context() as fault:
            fault.setattr(os, "replace", hold_stage)
            try:
                blocker = api.post(f"/jobs/{parent}/sac-candidates", json={**request, "idempotency_key": "blocker"})
                assert blocker.status_code == 202, blocker.text
                assert ready.wait(40), "blocking candidate did not reach its completed stage"
                queued = api.post(f"/jobs/{source}/retry", json=retry)
                assert queued.status_code == 202, queued.text
                target = queued.json()["job_id"]
                assert api.get(f"/jobs/{target}").json()["status"] == "pending"
                # External database fault; this is negative evidence, never a
                # fabricated positive stop receipt or a production repair.
                _storage_fault(jobs, source, lambda run: run.update(
                    restart_stop_unverified={"reason": "synthetic-unverified-stop"}))
                checkpoint = jobs / source / "checkpoints/in_progress"
                saved = {p: p.read_bytes() for p in checkpoint.iterdir() if p.is_file()}
            finally:
                release.set()
            failed = wait(api, target)
            assert failed["status"] == "failed", failed
            assert "RecoveryStopUnverifiedError" in failed["error"] and "凭据" in failed["error"], failed
            assert not (jobs / target / "checkpoints").exists()
            assert api.get(f"/jobs/{target}/model").status_code != 200
            assert all(p.read_bytes() == raw for p, raw in saved.items())


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("negative", ["legacy", "fence"])
def test_candidate_recovery_ancestor_stop_refusal_survives_reopen(tmp_path, monkeypatch, family, negative):
    jobs, _, source, _ = _failed_candidate(tmp_path, family, monkeypatch)
    original_replace = os.replace
    faults = []

    def fail_stage(src, dst, *args, **kwargs):
        path = Path(dst)
        fail = (path.parent.name == "stages" and path.parent.parent.parent == jobs
                and path.parent.parent.name.startswith("retry-")
                and json.loads(Path(src).read_bytes()).get("status") == "succeeded")
        result = original_replace(src, dst, *args, **kwargs)
        if fail:
            faults.append(path)
            raise OSError("synthetic recovered stage failure")
        return result

    with TestClient(create_app(jobs_dir=jobs)) as api:
        with monkeypatch.context() as boundary:
            boundary.setattr(os, "replace", fail_stage)
            accepted = api.post(f"/jobs/{source}/retry", json={"idempotency_key": "ancestor-child"})
            assert accepted.status_code == 202, accepted.text
            child = accepted.json()["job_id"]
            assert wait(api, child)["status"] == "failed"
        assert len(faults) == 1
        body = dict(idempotency_key="ancestor-grandchild")
        assert api.post(f"/jobs/{child}/retry/validate", json=body).json()["eligible"]
        if negative == "legacy":
            _storage_fault(jobs, source, lambda run: run.update(error="服务重启前被中断（孤儿任务，无 worker 接管）"))
        else:
            _storage_fault(jobs, source, lambda run: run.update(restart_stop_unverified=False))
    saved = {p: p.read_bytes() for run in (source, child)
             for p in (jobs / run / "checkpoints/in_progress").iterdir() if p.is_file()}
    for _ in range(2):
        with TestClient(create_app(jobs_dir=jobs)) as api:
            before = api.get("/jobs").json()
            preview = api.post(f"/jobs/{child}/retry/validate", json=body)
            assert preview.status_code == 200 and not preview.json()["eligible"], preview.text
            assert preview.json()["issues"][0]["code"] == "RECOVERY_STOP_UNVERIFIED"
            refused = api.post(f"/jobs/{child}/retry", json=body)
            assert refused.status_code == 409 and refused.json()["error"]["code"] == "RECOVERY_STOP_UNVERIFIED"
            assert api.get("/jobs").json() == before
            assert all(p.read_bytes() == raw for p, raw in saved.items())


if __name__ == "__main__":
    _host(sys.argv[1], sys.argv[2], without_proof="with-proof" not in sys.argv[3:])
