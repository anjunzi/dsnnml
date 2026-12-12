"""HTTP retry must stop directory observation when maintenance protects it."""
import hashlib
import json
import os
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.http_acceptance_support import wait_for_job
from tests.service.supervised_checkpoint_fault import configure
from tests.service.supervised_checkpoint_fault import runner as supervised_runner
from tests.service.temporal_scan_site.sitecustomize import install
from tests.service.test_s3_temporal_inputs import approved_temporal


def test_retry_stops_before_another_protected_directory_entry(
        tmp_path, monkeypatch, location="worker", window="entry", scan_number=1, protect=True):
    jobs, control = tmp_path / "jobs", tmp_path / "source-fault.json"
    configure(control, mode="batch", epoch=1, batches=0, fatal=True,
              message="synthetic temporal source committed")
    with approved_temporal(tmp_path) as (body, _, inputs, fixture):
        body["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = 2
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs, runner=supervised_runner(control))) as api:
            accepted = api.post("/production-orders", json=body)
            assert accepted.status_code == 202, accepted.text
            source = accepted.json()["job_id"]
            done = wait_for_job(api, source)
            assert done["status"] == "failed" and "synthetic temporal source committed" in done["error"], done
        original = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                    for folder in (jobs / source, tmp_path / "cache") for p in folder.rglob("*") if p.is_file()}
        objects = dict(fixture.objects)
        progress = jobs / source / "checkpoints/in_progress"
        settings = dict(directory=str(progress), audit_paths=[str(p) for p in original],
                        window=window, scan=scan_number, protect=protect)
        (tmp_path / "scan-fault.json").write_text(json.dumps(settings))
        launch, armed = subprocess.Popen, []

        def start(command, *args, **kwargs):
            if "pod_projection_worker" in str(command) and not armed:
                armed.append(True)
                env = dict(kwargs.get("env") or os.environ)
                env["DSNNML_TEST_TEMPORAL_SCAN_ROOT"] = str(tmp_path)
                env["PYTHONPATH"] = str(Path(__file__).parent / "temporal_scan_site") + os.pathsep + env.get("PYTHONPATH", "")
                kwargs["env"] = env
            return launch(command, *args, **kwargs)

        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            before_jobs = api.get("/jobs").json()
            with monkeypatch.context() as patch:
                if location == "worker":
                    patch.setattr(subprocess, "Popen", start)
                else:
                    # Record originals before installing the file-system probe.
                    patch.setattr(os, "scandir", os.scandir)
                    patch.setattr(Path, "open", Path.open)
                    install(tmp_path)
                response = api.post(f"/jobs/{source}/retry", json={})
            if location == "worker":
                assert armed == [True]
            assert json.loads((tmp_path / "scan-observed.json").read_text()) == dict(
                directory=str(progress), scan=scan_number, window=window)
            audit = tmp_path / "scan-extra-access.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            if protect:
                assert response.status_code == 409, response.text
                assert response.json()["error"]["code"] == "RECOVERY_STOP_UNVERIFIED"
                assert api.get("/jobs").json() == before_jobs
            else:
                assert response.status_code == 202, response.text
                target = response.json()["job_id"]
                done = wait_for_job(api, target)
                assert done["status"] == "succeeded", done
                assert done["summary"]["resumed_from_epoch"] == 1
                assert done["summary"]["resume_source_job_id"] == source
                assert [e["epoch"] for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"] == [2]
                assert api.get(f"/jobs/{target}/model").status_code == 200
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
        assert fixture.objects == objects


def test_retry_does_not_advance_directory_protected_on_open(tmp_path, monkeypatch):
    test_retry_stops_before_another_protected_directory_entry(tmp_path, monkeypatch, window="enter")


@pytest.mark.parametrize("window", ["entry", "enter", "close", "close_error"])
def test_retry_final_worker_directory_refuses_protection(tmp_path, monkeypatch, window):
    test_retry_stops_before_another_protected_directory_entry(
        tmp_path, monkeypatch, window=window, scan_number=2)


@pytest.mark.parametrize("window", ["entry", "enter", "close", "close_error"])
def test_retry_parent_directory_refuses_protection(tmp_path, monkeypatch, window):
    test_retry_stops_before_another_protected_directory_entry(
        tmp_path, monkeypatch, location="parent", window=window)


@pytest.mark.parametrize("window", ["close", "close_error"])
def test_retry_first_worker_directory_close_refuses_protection(tmp_path, monkeypatch, window):
    test_retry_stops_before_another_protected_directory_entry(tmp_path, monkeypatch, window=window)


@pytest.mark.parametrize("location", ["worker", "parent"])
def test_retry_normal_directory_observation_preserves_remaining_epochs(tmp_path, monkeypatch, location):
    test_retry_stops_before_another_protected_directory_entry(tmp_path, monkeypatch, location=location, protect=False)
