"""Actual frozen CNN/LSTM retry refuses sources protected after file reads."""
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


def test_cnn_temporal_retry_protected_source_manifest_stops_payload_read(
        tmp_path, monkeypatch, phase="manifest", protect=True, epoch=1, batch=False, custom=False):
    jobs = tmp_path / "jobs"
    data = _data(tmp_path / "parent.npz")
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
        body = cnn_request(api, jobs / parent, tmp_path)
    original = {p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (jobs / parent).rglob("*") if p.is_file()}
    original[data] = hashlib.sha256(data.read_bytes()).hexdigest()
    temporal = ArtifactRef(**body["data_bindings"]["cnn.training_data"]).local_path()
    original[temporal] = hashlib.sha256(temporal.read_bytes()).hexdigest()
    body["recipe_snapshot"]["nodes"][1]["parameters"].update(epochs=2, checkpoint_interval_batches=int(batch))
    start, source_armed = BaseProcess.start, []

    def launch_source(process, *args, **kwargs):
        for workspace in jobs.iterdir():
            if not workspace.is_dir() or workspace.name == parent or not (workspace / "order.json").is_file():
                continue
            stages = [json.loads(p.read_text()) for p in (workspace / "stages").glob("*.json")]
            if not source_armed and any(s["component"] == "LSTMBlackbox" and s["status"] == "running" for s in stages):
                with (tmp_path / "cnn-temporal-source-fault.json").open("x") as stream:
                    json.dump(dict(workspace=str(workspace), epoch=epoch, batches=int(batch)), stream)
                source_armed.append(workspace)
                with monkeypatch.context() as environment:
                    environment.setenv("DSNNML_TEST_CNN_TEMPORAL_SOURCE_ROOT", str(tmp_path))
                    environment.setenv("PYTHONPATH", str(Path(__file__).parent / "cnn_temporal_source_site")
                                       + os.pathsep + os.environ.get("PYTHONPATH", ""))
                    return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", launch_source)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post("/production-orders", json=body)
            assert accepted.status_code == 202, accepted.text
            source = accepted.json()["job_id"]
            done = wait_for_job(api, source)
            assert done["status"] == "failed" and "frozen temporal progress saved" in done["error"], done
    assert source_armed == [jobs / source]
    source_observed = json.loads((tmp_path / "cnn-temporal-source-observed.json").read_text())
    assert source_observed["manifest"]["completed_epoch"] == epoch
    assert source_observed["manifest"].get("completed_batches", 0) == int(batch)
    original.update({p: hashlib.sha256(p.read_bytes()).hexdigest() for p in (jobs / source).rglob("*") if p.is_file()})
    progress = jobs / source / "cnn_temporal_training"
    manifest, = progress.glob("*-resume.json")
    payload = progress / json.loads(manifest.read_text())["checkpoint_file"]
    trigger = manifest if phase == "manifest" else payload
    trigger_read = 2 if phase == "payload" else 1
    start, armed = BaseProcess.start, []

    def launch(process, *args, **kwargs):
        for workspace in jobs.iterdir():
            if not workspace.is_dir() or workspace.name in {parent, source} or not (workspace / "order.json").is_file():
                continue
            stages = [json.loads(p.read_text()) for p in (workspace / "stages").glob("*.json")]
            if not armed and any(s["component"] == "LSTMBlackbox" and s["status"] == "running" for s in stages):
                with (tmp_path / "cnn-temporal-read-fault.json").open("x") as stream:
                    json.dump(dict(trigger=str(trigger), protected=str(payload), protect=protect, trigger_read=trigger_read), stream)
                armed.append(workspace)
                with monkeypatch.context() as environment:
                    environment.setenv("DSNNML_TEST_CNN_TEMPORAL_READ_ROOT", str(tmp_path))
                    environment.setenv("PYTHONPATH", str(Path(__file__).parent / "cnn_temporal_read_site")
                                       + os.pathsep + os.environ.get("PYTHONPATH", ""))
                    return start(process, *args, **kwargs)
        return start(process, *args, **kwargs)

    with monkeypatch.context() as boundary:
        boundary.setattr(BaseProcess, "start", launch)
        with TestClient(create_app(jobs_dir=jobs)) as api:
            accepted = api.post(f"/jobs/{source}/retry", json={})
            assert accepted.status_code == 202, accepted.text
            target = accepted.json()["job_id"]
            done = wait_for_job(api, target)
            assert armed == [jobs / target], done
            observed = json.loads((tmp_path / "cnn-temporal-read-observed.json").read_text())
            assert observed == dict(trigger=str(trigger), protected=str(payload), stream_closed=True, trigger_read=trigger_read)
            assert not (tmp_path / "protected-file-opens.jsonl").exists()
            stages = api.get(f"/jobs/{target}/stages").json()
            network, = [s for s in stages if s["component"] == "LSTMBlackbox"]
            assert network["execution_runtime"]["executor"] == "node_process"
            epochs = [e["epoch"] for e in api.get(f"/jobs/{target}/events").json() if e["event"] == "epoch"]
            if protect:
                assert done["status"] == "failed" and "维护任务卷" in done["error"], done
                assert not epochs
                assert not list((jobs / target / "cnn_temporal_training").glob("*.pt"))
                assert api.get(f"/jobs/{target}/model").status_code != 200
            else:
                assert done["status"] == "succeeded", done
                assert epochs == list(range(epoch + 1, 3))
                card = api.get(f"/jobs/{target}/card")
                assert card.status_code == 200, card.text
                training = card.json()["training"]
                assert training["resumed_from_epoch"] == epoch
                assert training["resumed_from_batch"] == int(batch)
                assert training["resume_source_job_id"] == source
                assert api.get(f"/jobs/{target}/model").status_code == 200
    assert all(hashlib.sha256(p.read_bytes()).hexdigest() == digest for p, digest in original.items())


def test_cnn_temporal_retry_protected_payload_cannot_train(tmp_path, monkeypatch):
    test_cnn_temporal_retry_protected_source_manifest_stops_payload_read(tmp_path, monkeypatch, phase="payload")


def test_cnn_temporal_retry_protected_digest_cannot_reopen_payload(tmp_path, monkeypatch):
    test_cnn_temporal_retry_protected_source_manifest_stops_payload_read(tmp_path, monkeypatch, phase="digest")


@pytest.mark.parametrize("custom,epoch,batch,protect", [
    (custom, epoch, batch, protect)
    for custom in (False, True) for epoch, batch in ((1, False), (2, False), (0, True))
    for protect in (False, True) if (custom, epoch, batch, protect) != (False, 1, False, True)
])
def test_cnn_temporal_source_positions_and_designs(tmp_path, monkeypatch, custom, epoch, batch, protect):
    test_cnn_temporal_retry_protected_source_manifest_stops_payload_read(
        tmp_path, monkeypatch, phase="payload", protect=protect, epoch=epoch, batch=batch, custom=custom)
