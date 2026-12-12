"""Strict HTTP retry must not continue after its POD evidence is protected."""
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
from tests.service.temporal_projection_read_site.sitecustomize import install
from tests.service.test_s3_temporal_inputs import approved_temporal


def test_retry_refuses_after_pod_manifest_read(
        tmp_path, monkeypatch, location="parent", selected="manifest", protect=True, epochs=2, payload_read=1):
    jobs, control = tmp_path / "jobs", tmp_path / "source-fault.json"
    configure(control, mode="batch", epoch=1, batches=0, fatal=True,
              message="synthetic temporal source committed")
    with approved_temporal(tmp_path) as (body, _, inputs, fixture):
        body["recipe_snapshot"]["nodes"][1]["parameters"]["epochs"] = epochs
        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs, runner=supervised_runner(control))) as api:
            accepted = api.post("/production-orders", json=body)
            assert accepted.status_code == 202, accepted.text
            source = accepted.json()["job_id"]
            done = wait_for_job(api, source)
            assert done["status"] == "failed" and "synthetic temporal source committed" in done["error"], done
        original = {p: hashlib.sha256(p.read_bytes()).hexdigest()
                    for folder in (jobs / source, tmp_path / "cache") for p in folder.rglob("*") if p.is_file()}
        objects = dict(fixture.objects)
        manifest, = [p for p in (jobs / source / "stages").glob("*.json")
                     if json.loads(p.read_text())["component"] == "PODReducer"]
        projection = Path(json.loads(manifest.read_text())["artifacts"]["checkpoint"])
        dataset, = [p for p, digest in original.items()
                    if digest == body["data_bindings"]["pod.snapshots"]["checksum"].split(":")[-1]]
        trigger = manifest if selected == "manifest" else projection
        if selected.startswith("dataset"):
            trigger = dataset
        settings = dict(trigger=str(trigger), audit_paths=[str(p) for p in original],
                        dataset=str(dataset), selected=selected, occurrence=payload_read, protect=protect)
        (tmp_path / "projection-read-fault.json").write_text(json.dumps(settings))
        launch, armed, late_children = subprocess.Popen, [], []

        def start(command, *args, **kwargs):
            if (location == "parent" and protect and (tmp_path / "projection-read-observed.json").exists()
                    and "pod_projection_worker" in str(command)):
                late_children.append(command)
            if location == "worker" and "pod_projection_worker" in str(command) and not armed:
                armed.append(True)
                env = dict(kwargs.get("env") or os.environ)
                env["DSNNML_TEST_TEMPORAL_PROJECTION_ROOT"] = str(tmp_path)
                env["PYTHONPATH"] = str(Path(__file__).parent / "temporal_projection_read_site") + os.pathsep + env.get("PYTHONPATH", "")
                kwargs["env"] = env
            return launch(command, *args, **kwargs)

        with TestClient(create_app(jobs_dir=jobs, s3_inputs=inputs)) as api:
            before_jobs = api.get("/jobs").json()
            with monkeypatch.context() as patch:
                patch.setattr(subprocess, "Popen", start)
                if location == "parent":
                    patch.setattr(Path, "open", Path.open)
                    install(tmp_path)
                response = api.post(f"/jobs/{source}/retry", json={})
            if location == "worker":
                assert armed == [True]
            assert json.loads((tmp_path / "projection-read-observed.json").read_text()) == dict(
                trigger=str(trigger), stream_closed=True, selected=selected, occurrence=payload_read)
            audit = tmp_path / "projection-extra-opens.jsonl"
            assert not audit.exists(), audit.read_text() if audit.exists() else ""
            if protect:
                assert not late_children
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
                assert [e["epoch"] for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"] == list(range(2, epochs + 1))
                assert api.get(f"/jobs/{target}/model").status_code == 200
        assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())
        assert fixture.objects == objects


def test_retry_refuses_after_pod_projection_digest(tmp_path, monkeypatch):
    test_retry_refuses_after_pod_manifest_read(tmp_path, monkeypatch, selected="digest")


def test_retry_refuses_after_projection_reference_checksum(tmp_path, monkeypatch):
    test_retry_refuses_after_pod_manifest_read(tmp_path, monkeypatch, selected="reference")


@pytest.mark.parametrize("occurrence", [1, 2], ids=["pod", "network"])
def test_retry_worker_refuses_after_projection_reference_checksum(tmp_path, monkeypatch, occurrence):
    # Select the independent checksum after the NPZ closes, not an earlier
    # descriptor check that happens to read the same file.
    test_retry_refuses_after_pod_manifest_read(tmp_path, monkeypatch, location="worker",
                                              selected="after_dataset_reference", payload_read=occurrence)


def test_retry_refuses_after_pod_projection_payload(tmp_path, monkeypatch):
    test_retry_refuses_after_pod_manifest_read(tmp_path, monkeypatch, location="worker", selected="payload")


def test_retry_worker_refuses_after_bounded_dataset_read(tmp_path, monkeypatch):
    test_retry_refuses_after_pod_manifest_read(tmp_path, monkeypatch, location="worker", selected="dataset")


@pytest.mark.parametrize("selected", ["dataset_reference", "dataset_zip"])
def test_retry_worker_refuses_while_loading_dataset(tmp_path, monkeypatch, selected):
    test_retry_refuses_after_pod_manifest_read(tmp_path, monkeypatch, location="worker", selected=selected)


def test_retry_refuses_after_training_observer_projection_payload(tmp_path, monkeypatch):
    test_retry_refuses_after_pod_manifest_read(tmp_path, monkeypatch, location="worker", selected="payload", payload_read=2)


@pytest.mark.parametrize("selected", ["manifest", "digest"])
def test_retry_worker_refuses_protected_pod_stage_bytes(tmp_path, monkeypatch, selected):
    test_retry_refuses_after_pod_manifest_read(tmp_path, monkeypatch, location="worker", selected=selected)


@pytest.mark.parametrize("location,selected,epochs,payload_read", [
    ("parent", "manifest", 2, 1), ("parent", "digest", 1, 1),
    ("worker", "payload", 2, 1), ("worker", "payload", 1, 2),
])
def test_normal_projection_observation_keeps_progress_and_budget(
        tmp_path, monkeypatch, location, selected, epochs, payload_read):
    test_retry_refuses_after_pod_manifest_read(tmp_path, monkeypatch, location=location,
        selected=selected, epochs=epochs, payload_read=payload_read, protect=False)
