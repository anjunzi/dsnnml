"""Candidate CPU batch resume, frozen parent, paired evaluation; two epochs per fit."""

import json
import os
from pathlib import Path

import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.runner import DefaultJobRunner, build_production_node_runner_registry
from tests.service.test_cnn_api import _wait
from tests.service.test_lstm_candidate_api import _body, _hashes
from tests.service.test_lstm_designed_chain import request as designed_request
from tests.service.test_lstm_pinn_candidate_api import body as physics_body
from tests.service.test_lstm_pinn_candidate_api import request as physics_request
from tests.service.test_lstm_snapshot_api import _request, _submit


@pytest.mark.parametrize("family", ["preset", "designed", "physics"])
def test_candidate_first_batch_retry_matches_continuous_candidate(tmp_path, monkeypatch, family):
    request = {"preset": _request, "designed": designed_request, "physics": physics_request}[family](tmp_path)
    request["device"] = "cpu"
    network = next(node for node in request["recipe_snapshot"]["nodes"] if node["component"] == "LSTMBlackbox")
    network["parameters"]["checkpoint_interval_batches"] = 1
    jobs = tmp_path / "jobs"
    runner = DefaultJobRunner(node_runners=build_production_node_runner_registry("LSTMBlackbox"))
    with TestClient(create_app(jobs_dir=jobs, runner=runner)) as client:
        parent, _ = _submit(client, request)
        with client.app.state.manager._lock:
            future = client.app.state.manager._futures.get(parent)
        if future is not None:
            future.result(timeout=10)
        parent_files = _hashes(jobs / parent)
        body = (physics_body if family == "physics" else _body)(tmp_path)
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
            response = client.post(f"/jobs/{parent}/candidates", json=body)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = _wait(client, source)
            assert failed["status"] == "failed", failed
            assert "candidate batch pointer outage" in failed["error"]
        client.app.state.manager.shutdown(wait=True)
        source_files = _hashes(jobs / source)

    with TestClient(create_app(jobs_dir=jobs)) as client:
        report = client.post(f"/jobs/{parent}/candidates/validate", json=body)
        assert report.status_code == 200 and report.json()["eligible"], report.text
        response = client.post(f"/jobs/{parent}/candidates", json=body)
        assert response.status_code == 202, response.text
        fresh = response.json()["job_id"]
        complete = _wait(client, fresh)
        assert complete["status"] == "succeeded", complete.get("error")
        assert complete["summary"]["resumed_from_batch"] == 0
        assert complete["summary"]["resume_source_job_id"] == ""
        response = client.post(f"/jobs/{source}/retry", json={})
        assert response.status_code == 202, response.text
        target = response.json()["job_id"]
        actual = _wait(client, target)
        assert actual["status"] == "succeeded", actual.get("error")
        assert actual["summary"]["resumed_from_epoch"] == 0
        assert actual["summary"]["resumed_from_batch"] == 1
        assert actual["summary"]["resume_source_job_id"] == source
        if family == "physics":
            assert actual["summary"]["pinn_enabled"] is True
            assert actual["summary"]["pinn_equations"] == ["temperature_bound", "mass_conservation"]
            assert actual["summary"]["constraint_residuals"] == complete["summary"]["constraint_residuals"]
        assert actual["summary"]["candidate_assessment"]["datasets"] == complete["summary"]["candidate_assessment"]["datasets"]
        snapshots = [torch.load(jobs / run / "lstm/lstm_blackbox.pt", map_location="cpu", weights_only=True)
                     for run in (parent, fresh, target)]
        for key, value in snapshots[1]["state_dict"].items():
            assert torch.equal(value, snapshots[2]["state_dict"][key]), key
        for key in ("input_mean", "input_std", "output_mean", "output_std"):
            assert torch.equal(snapshots[0]["state_dict"][key], snapshots[2]["state_dict"][key])
        client.app.state.manager.shutdown(wait=True)
        assert not list((jobs / target / "checkpoints" / "in_progress").glob("*-resume.json"))
        assert _hashes(jobs / parent) == parent_files
        assert _hashes(jobs / source) == source_files
