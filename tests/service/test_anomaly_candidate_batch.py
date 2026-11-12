"""Same-parent candidate batch recovery; every fit at most two CPU epochs."""

import json
import os
from pathlib import Path
from threading import Event

import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service import test_anomaly_candidate_api as candidates
from tests.service.test_anomaly_api import _request, _wait
from tests.service.test_anomaly_resume_api import _inline_runner
from tests.service.test_transformer_designed_chain import request as designed_request


@pytest.mark.parametrize("family", ["preset", "designed"])
def test_candidate_restores_own_first_batch_not_parent_or_other_candidate(tmp_path, monkeypatch, family):
    def parent_request(path):
        value = (_request if family == "preset" else designed_request)(path)
        value["recipe_snapshot"]["nodes"][0]["parameters"]["checkpoint_interval_batches"] = 1
        return value

    monkeypatch.setattr(candidates, "_request", parent_request)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=_inline_runner())) as client:
        parent = candidates._parent(client, tmp_path)
        parent_files = candidates._hashes(jobs / parent)
        body = candidates._body(tmp_path)
        body["batch_size"] = 5
        real_replace = os.replace

        def fail(source, destination, *args, **kwargs):
            target = Path(destination)
            if target.parent.name == "in_progress" and target.name.endswith("-resume.json"):
                manifest = json.loads(Path(source).read_text(encoding="utf-8"))
                if manifest["completed_epoch"] == 0 and manifest.get("completed_batches") == 2:
                    raise OSError("candidate batch pointer outage")
            return real_replace(source, destination, *args, **kwargs)

        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", fail)
            submitted = client.post(f"/jobs/{parent}/candidates", json=body)
            assert submitted.status_code == 202, submitted.text
            source = submitted.json()["job_id"]
            failed = _wait(client, source)
            assert failed["status"] == "failed", failed
            assert "candidate batch pointer outage" in failed["error"]
        source_files = candidates._hashes(jobs / source)

    with TestClient(create_app(jobs_dir=jobs)) as client:
        preview = client.post(f"/jobs/{parent}/candidates/validate", json=body)
        assert preview.status_code == 200 and preview.json()["eligible"], preview.text
        fresh_response = client.post(f"/jobs/{parent}/candidates", json=body)
        assert fresh_response.status_code == 202, fresh_response.text
        fresh = fresh_response.json()["job_id"]
        complete = _wait(client, fresh)
        assert complete["status"] == "succeeded", complete.get("error")
        assert complete["summary"]["resumed_from_batch"] == 0
        assert complete["summary"]["resume_source_job_id"] == ""
        response = client.post(f"/jobs/{source}/retry", json={})
        assert response.status_code == 202, response.text
        resumed_id = response.json()["job_id"]
        resumed = _wait(client, resumed_id)
        assert resumed["status"] == "succeeded", resumed.get("error")
        assert resumed["summary"]["resumed_from_epoch"] == 0
        assert resumed["summary"]["resumed_from_batch"] == 1
        assert resumed["summary"]["resume_source_job_id"] == source
        assert resumed["summary"]["incremental"]["parent_job_id"] == parent
        actual_assessment = resumed["summary"]["candidate_assessment"]
        assert actual_assessment["datasets"] == complete["summary"]["candidate_assessment"]["datasets"]
        assert actual_assessment["threshold_policy"] == "each_delivered_model_fixed_threshold"
        card = client.get(f"/jobs/{resumed_id}/card").json()
        assert card["evaluation"]["candidate_assessment"] == actual_assessment
        left = torch.load(jobs / fresh / "anomaly/transformer_anomaly.pt", map_location="cpu", weights_only=True)
        right = torch.load(jobs / resumed_id / "anomaly/transformer_anomaly.pt", map_location="cpu", weights_only=True)
        for key in left["state_dict"]:
            assert torch.equal(left["state_dict"][key], right["state_dict"][key]), key
        assert torch.equal(left["normalization_mean"], right["normalization_mean"])
        assert torch.equal(left["normalization_scale"], right["normalization_scale"])
        client.app.state.manager.shutdown(wait=True)
        assert candidates._hashes(jobs / parent) == parent_files
        assert candidates._hashes(jobs / source) == source_files


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("mode", ["cancel", "corrupt"])
def test_candidate_batch_cancellation_and_corrupt_progress(tmp_path, monkeypatch, family, mode):
    def parent_request(path):
        value = (_request if family == "preset" else designed_request)(path)
        value["recipe_snapshot"]["nodes"][0]["parameters"]["checkpoint_interval_batches"] = 1
        return value

    monkeypatch.setattr(candidates, "_request", parent_request)
    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=_inline_runner())) as client:
        parent = candidates._parent(client, tmp_path)
        parent_files = candidates._hashes(jobs / parent)
        body = candidates._body(tmp_path)
        body.pop("assessment")
        ready, release = Event(), Event()
        real_replace = os.replace

        def interrupt(source, destination, *args, **kwargs):
            result = real_replace(source, destination, *args, **kwargs)
            target = Path(destination)
            if target.parent.name == "in_progress" and target.name.endswith("-resume.json"):
                manifest = json.loads(target.read_text(encoding="utf-8"))
                if manifest["completed_epoch"] == 0 and manifest.get("completed_batches") == 1:
                    if mode == "corrupt":
                        raise OSError("candidate interrupted after batch commit")
                    ready.set()
                    if not release.wait(20):
                        raise TimeoutError("test failed to release checkpoint write")
            return result

        with monkeypatch.context() as patch:
            patch.setattr(os, "replace", interrupt)
            response = client.post(f"/jobs/{parent}/candidates", json=body)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            if mode == "cancel":
                try:
                    assert ready.wait(15)
                    canceled = client.post(f"/jobs/{source}/cancel", json={"reason": "batch boundary"})
                    assert canceled.status_code == 200, canceled.text
                finally:
                    release.set()
            result = _wait(client, source)
        assert result["status"] == ("canceled" if mode == "cancel" else "failed"), result
        assert client.get(f"/jobs/{source}/model").status_code == 409
        if mode == "cancel":
            stage = client.get(f"/jobs/{source}/stages").json()[0]
            assert stage["cancel_safe_point"] == "anomaly_batch_complete"
            assert client.post(f"/jobs/{source}/retry", json={}).status_code == 409
        else:
            root = jobs / source / "checkpoints" / "in_progress"
            manifest = json.loads(next(root.glob("*-resume.json")).read_text(encoding="utf-8"))
            (root / manifest["checkpoint_file"]).write_bytes(b"bad-test-state")
            source_files = candidates._hashes(jobs / source)

            def forbidden(*args, **kwargs):
                pytest.fail("corrupt candidate progress must not execute Adam.step")

            monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
            response = client.post(f"/jobs/{source}/retry", json={})
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            failed = _wait(client, target)
            assert failed["status"] == "failed", failed
            assert "batch recovery requires valid direct progress" in failed["error"]
            assert client.get(f"/jobs/{target}/model").status_code == 409
            assert candidates._hashes(jobs / source) == source_files
        client.app.state.manager.shutdown(wait=True)
        assert candidates._hashes(jobs / parent) == parent_files


@pytest.mark.parametrize("family", ["preset", "designed"])
def test_candidate_batch_mode_assessment_failure_retries_delivery_only(tmp_path, monkeypatch, family):
    def parent_request(path):
        value = (_request if family == "preset" else designed_request)(path)
        value["recipe_snapshot"]["nodes"][0]["parameters"]["checkpoint_interval_batches"] = 2
        return value

    monkeypatch.setattr(candidates, "_request", parent_request)
    candidates.test_assessment_failure_retains_completed_epochs_for_delivery_only_retry(tmp_path, monkeypatch)
