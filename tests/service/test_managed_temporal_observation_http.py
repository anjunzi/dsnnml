"""Strict retry observation obeys maintenance protection before more reads."""
import hashlib
import json
import os
import subprocess
from contextlib import contextmanager
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.supervised_checkpoint_fault import configure
from tests.service.supervised_checkpoint_fault import runner as supervised_runner
from tests.service.test_s3_temporal_inputs import approved_temporal


def test_temporal_retry_observation_refuses_protection_after_manifest_close(
        tmp_path, monkeypatch, window="parent", protect=True, epoch=1, epochs=2, unreferenced=False):
    jobs, control = tmp_path / "jobs", tmp_path / "source-fault.json"
    configure(control, mode="batch", epoch=epoch, batches=0, fatal=True,
              message="synthetic strict temporal source committed")
    with approved_temporal(tmp_path) as (body, _, inputs, fixture):
        body["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = epochs
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs, runner=supervised_runner(control))) as api:
            accepted = api.post("/production-orders", json=body)
            assert accepted.status_code == 202, accepted.text
            source = accepted.json()["job_id"]
            failed = wait_for_job(api, source)
            assert failed["status"] == "failed" and "strict temporal source committed" in failed["error"], failed
        source_root = jobs / source
        original = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                    for root in (source_root, tmp_path / "cache") for p in root.rglob("*") if p.is_file()}
        objects = dict(fixture.objects)
        progress = source_root / "checkpoints/in_progress"
        pointer, = progress.glob("*-resume.json")
        payload = progress / json.loads(pointer.read_text())["checkpoint_file"]
        if unreferenced:
            assert len(list(progress.glob("*.pt"))) == 2
            assert json.loads(pointer.read_text())["completed_epoch"] == epochs == epoch
        trigger = payload if window in {"worker_digest", "worker_payload", "parent_final_digest"} else pointer
        trigger_read = {"worker_digest": 1, "worker_payload": 2}.get(window, 3)
        opener, launch = Path.open, subprocess.Popen
        fired, reads, children, armed, finished = [], [], [], [], []

        @contextmanager
        def close_then_protect(stream):
            with stream:
                yield stream
            if protect:
                with opener(progress / ".maintainer-store.json", "x") as marker:
                    json.dump({"contract": "unverifiable-synthetic-storage"}, marker)
            fired.append(stream.closed)

        @contextmanager
        def closed_report(stream):
            with stream:
                yield stream
            finished.append(stream.closed)
            if window == "parent_report":
                with opener(progress / ".maintainer-store.json", "x") as marker:
                    json.dump({"contract": "unverifiable-synthetic-storage"}, marker)
                fired.append(stream.closed)

        def open_file(path, *args, **kwargs):
            mode = args[0] if args else kwargs.get("mode", "r")
            if ((fired or (progress / ".maintainer-store.json").exists())
                    and path.parent == progress and path.name != ".maintainer-store.json"):
                reads.append(str(path))
            stream = opener(path, *args, **kwargs)
            if path.name == "report.json" and path.parent.name.startswith("dsnnml-pod-evaluation-"):
                return closed_report(stream)
            if ((window == "parent" or window.startswith("parent_final") and finished)
                    and path == trigger and "r" in mode and not fired):
                return close_then_protect(stream)
            return stream

        def start_process(command, *args, **kwargs):
            if fired and "pod_projection_worker" in str(command):
                children.append(command)
            if window.startswith("worker_") and not armed and "pod_projection_worker" in str(command):
                with opener(tmp_path / "cnn-temporal-read-fault.json", "x") as stream:
                    json.dump(dict(trigger=str(trigger), protected=str(payload), protect=True, trigger_read=trigger_read,
                                   audit_paths=[str(path) for path in original] if window == "worker_payload" else []), stream)
                armed.append(True)
                env = dict(kwargs.get("env") or os.environ)
                env["DSNNML_TEST_CNN_TEMPORAL_READ_ROOT"] = str(tmp_path)
                env["PYTHONPATH"] = str(Path(__file__).parent / "cnn_temporal_read_site") + os.pathsep + env.get("PYTHONPATH", "")
                kwargs["env"] = env
            return launch(command, *args, **kwargs)

        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            before_jobs = api.get("/jobs").json()
            with monkeypatch.context() as patch:
                patch.setattr(Path, "open", open_file)
                patch.setattr(subprocess, "Popen", start_process)
                response = api.post(f"/jobs/{source}/retry", json={})
            if window.startswith("parent"):
                assert fired == [True]
                if window != "parent":
                    assert finished == [True]
            else:
                assert armed == [True]
                observed = json.loads((tmp_path / "cnn-temporal-read-observed.json").read_text())
                assert observed == dict(trigger=str(trigger), protected=str(payload), stream_closed=True, trigger_read=trigger_read)
                audit = tmp_path / "protected-file-opens.jsonl"
                assert not audit.exists(), audit.read_text() if audit.exists() else ""
            if protect:
                assert not children, "protected observation started another numerical worker"
                assert not reads, reads
                assert response.status_code == 409, response.text
                assert api.get("/jobs").json() == before_jobs
            elif unreferenced:
                assert response.status_code == 409, response.text
                assert response.json()["error"]["code"] == "RECOVERY_STOP_UNVERIFIED"
                assert api.get("/jobs").json() == before_jobs
            else:
                assert response.status_code == 202, response.text
                target = response.json()["job_id"]
                done = wait_for_job(api, target)
                assert done["status"] == "succeeded", done
                assert done["summary"]["resumed_from_epoch"] == epoch
                assert done["summary"]["resume_source_job_id"] == source
                assert [e["epoch"] for e in api.get(f"/jobs/{target}/events").json()
                        if e["event"] == "epoch"] == list(range(epoch + 1, epochs + 1))
                assert api.get(f"/jobs/{target}/model").status_code == 200
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
        assert fixture.objects == objects


def test_temporal_retry_worker_manifest_close_cannot_continue_reading(tmp_path, monkeypatch):
    test_temporal_retry_observation_refuses_protection_after_manifest_close(tmp_path, monkeypatch, window="worker_manifest")


def test_temporal_retry_worker_digest_close_cannot_load_payload(tmp_path, monkeypatch):
    test_temporal_retry_observation_refuses_protection_after_manifest_close(tmp_path, monkeypatch, window="worker_digest")


def test_temporal_retry_worker_payload_close_cannot_read_more_inputs(tmp_path, monkeypatch):
    test_temporal_retry_observation_refuses_protection_after_manifest_close(tmp_path, monkeypatch, window="worker_payload")


@pytest.mark.parametrize("window", ["parent_report", "parent_final", "parent_final_digest"])
def test_temporal_retry_final_parent_read_refuses_protection(tmp_path, monkeypatch, window):
    test_temporal_retry_observation_refuses_protection_after_manifest_close(tmp_path, monkeypatch, window=window)


@pytest.mark.parametrize("epoch,epochs", [(1, 2), (1, 1)])
def test_temporal_retry_normal_observation_keeps_original_progress(tmp_path, monkeypatch, epoch, epochs):
    test_temporal_retry_observation_refuses_protection_after_manifest_close(
        tmp_path, monkeypatch, protect=False, epoch=epoch, epochs=epochs)


def test_temporal_retry_keeps_unreferenced_completed_checkpoint_rejected(tmp_path, monkeypatch):
    # A fault immediately after the second pointer commit precedes removal of
    # the first payload. Do not silently prune that unexplained original file.
    test_temporal_retry_observation_refuses_protection_after_manifest_close(
        tmp_path, monkeypatch, protect=False, epoch=2, unreferenced=True)
