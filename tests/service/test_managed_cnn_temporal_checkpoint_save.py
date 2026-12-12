"""Frozen CNN/LSTM HTTP writes preserve protected progress and source models."""
import hashlib
import json
import os
from multiprocessing.process import BaseProcess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from tests.service.cnn_publication_support import _data, _request, cnn_request
from tests.service.http_acceptance_support import wait_for_job
from tests.service.test_cnn_design import apply_definition


def test_cnn_temporal_save_refuses_protection_after_payload_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="payload_close")


def test_designed_cnn_temporal_save_refuses_protection_after_payload_close(tmp_path, monkeypatch):
    _execute(tmp_path, monkeypatch, phase="payload_close", custom=True)


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("phase", ["payload_published", "manifest_close", "prune_scan", "normal"])
def test_cnn_temporal_save_boundaries_and_normal_delivery(tmp_path, monkeypatch, custom, phase):
    _execute(tmp_path, monkeypatch, phase=phase, custom=custom)


@pytest.mark.parametrize("custom", [False, True])
@pytest.mark.parametrize("phase", ["payload_close", "normal"])
def test_cnn_temporal_batch_save_protection_and_normal_delivery(tmp_path, monkeypatch, custom, phase):
    _execute(tmp_path, monkeypatch, phase=phase, custom=custom, batch=True)


def _hashes(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest() for p in root.rglob("*") if p.is_file()}


def _execute(tmp_path, monkeypatch, *, phase, custom=False, batch=False):
    jobs = tmp_path / "jobs"
    data = _data(tmp_path / "parent.npz")
    before_data = hashlib.sha256(data.read_bytes()).hexdigest()
    parent_body = _request(data)
    parent_body["recipe_snapshot"]["nodes"][0]["parameters"].update(
        input_variables=["temperature", "pressure"], output_variables=["mean_temperature", "mean_pressure"],
        grid_height=3, grid_width=4, epochs=1)
    if custom:
        apply_definition(parent_body["recipe_snapshot"]["nodes"][0]["parameters"])
    with TestClient(create_app(jobs_dir=jobs)) as api:
        accepted = api.post("/production-orders", json=parent_body)
        assert accepted.status_code == 202, accepted.text
        parent = accepted.json()["job_id"]
        done = wait_for_job(api, parent)
        assert done["status"] == "succeeded", done
    parent_before = _hashes(jobs / parent)
    start, armed, feature_hashes = BaseProcess.start, [], {}

    def start_process(process, *args, **kwargs):
        for workspace in jobs.iterdir():
            if not workspace.is_dir() or workspace.name == parent or not (workspace / "order.json").is_file():
                continue
            stages = [json.loads(p.read_text()) for p in (workspace / "stages").glob("*.json")]
            if not armed and any(s["component"] == "LSTMBlackbox" and s["status"] == "running" for s in stages):
                with (tmp_path / "checkpoint-save-fault.json").open("x") as stream:
                    json.dump(dict(workspace=str(workspace), phase=phase, progress_name="cnn_temporal_training"), stream)
                feature = workspace / "cnn_temporal_features.npz"
                feature_hashes[feature] = hashlib.sha256(feature.read_bytes()).hexdigest()
                armed.append(workspace)
                with monkeypatch.context() as environment:
                    environment.setenv("DSNNML_TEST_CHECKPOINT_SAVE_ROOT", str(tmp_path))
                    environment.setenv("PYTHONPATH", str(Path(__file__).parent / "checkpoint_save_site")
                                       + os.pathsep + os.environ.get("PYTHONPATH", ""))
                    return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with TestClient(create_app(jobs_dir=jobs)) as api:
        body = cnn_request(api, jobs / parent, tmp_path)
        body["recipe_snapshot"]["nodes"][1]["parameters"].update(epochs=2, checkpoint_interval_batches=int(batch))
        temporal = ArtifactRef(**body["data_bindings"]["cnn.training_data"]).local_path()
        temporal_before = hashlib.sha256(temporal.read_bytes()).hexdigest()
        with monkeypatch.context() as boundary:
            boundary.setattr(BaseProcess, "start", start_process)
            accepted = api.post("/production-orders", json=body)
            assert accepted.status_code == 202, accepted.text
            run = accepted.json()["job_id"]
            done = wait_for_job(api, run)
        assert armed == [jobs / run], done
        observed = json.loads((tmp_path / "checkpoint-save-observed.json").read_text())
        audit = tmp_path / "checkpoint-save-access.jsonl"
        assert not audit.exists(), audit.read_text() if audit.exists() else ""
        events = api.get(f"/jobs/{run}/events").json()
        expected = [1, 2] if phase == "normal" else ([1] if phase == "prune_scan" else [])
        assert [e["epoch"] for e in events if e["event"] == "epoch"] == expected
        starts = [e for e in events if e["event"] == "run_start"]
        assert len(starts) == 1 and starts[0]["checkpoint_interval_batches"] == int(batch)
        if phase == "normal":
            assert done["status"] == "succeeded", done
            assert api.get(f"/jobs/{run}/model").status_code == 200
        else:
            assert done["status"] == "failed" and "维护任务卷" in done["error"], done
            assert api.get(f"/jobs/{run}/model").status_code != 200
    if phase == "normal":
        progress = jobs / run / "cnn_temporal_training"
        manifest, = progress.glob("*-resume.json")
        payload, = progress.glob("*.pt")
        metadata = json.loads(manifest.read_text())
        assert metadata["completed_epoch"] == 2 and metadata["checkpoint_file"] == payload.name
        if batch:
            assert metadata["completed_batches"] == 0
            assert all(not Path(p).exists() for p in observed["before"] if p.endswith(".pt"))
        else:
            retained = {str(manifest), str(payload)}
            assert retained <= set(observed["before"])
            assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == observed["before"][p] for p in retained)
            assert all(not Path(p).exists() for p in set(observed["before"]) - retained)
    else:
        assert all(hashlib.sha256(Path(p).read_bytes()).hexdigest() == value for p, value in observed["before"].items())
    if phase == "prune_scan":
        assert len([p for p in observed["before"] if p.endswith(".pt")]) == 2
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == value for p, value in feature_hashes.items())
    assert _hashes(jobs / parent) == parent_before
    assert hashlib.sha256(data.read_bytes()).hexdigest() == before_data
    assert hashlib.sha256(temporal.read_bytes()).hexdigest() == temporal_before
