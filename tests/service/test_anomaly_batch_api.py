"""CPU batch recovery through HTTP and a reopened service, two epochs per fit."""

import json
import os
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_anomaly_api import _dataset, _request, _wait
from tests.service.test_anomaly_finalize_recovery import _epoch_manifests
from tests.service.test_anomaly_resume_api import _inline_runner, _submit
from tests.service.test_transformer_designed_chain import request as designed_request


@pytest.mark.parametrize("family", ["preset", "designed"])
@pytest.mark.parametrize("damage", [False, True])
def test_first_epoch_batch_survives_service_reopen_and_http_retry(tmp_path, monkeypatch, family, damage):
    path = tmp_path / "windows.npz"
    _dataset(path)
    request = (_request if family == "preset" else designed_request)(path)
    params = request["recipe_snapshot"]["nodes"][0]["parameters"]
    params.update(epochs=2, batch_size=5, checkpoint_interval_batches=1)
    jobs = tmp_path / "jobs"
    real_replace = os.replace
    faults = []

    def replace(source, destination, *args, **kwargs):
        target = Path(destination)
        if target.parent.name == "in_progress" and target.name.endswith("-resume.json"):
            manifest = json.loads(Path(source).read_text(encoding="utf-8"))
            if manifest["completed_epoch"] == 0 and manifest.get("completed_batches") == 2:
                faults.append(True)
                raise OSError("injected batch pointer outage")
        return real_replace(source, destination, *args, **kwargs)

    with monkeypatch.context() as patch:
        patch.setattr(os, "replace", replace)
        app = create_app(jobs_dir=jobs, runner=_inline_runner())
        with TestClient(app) as client:
            source_id = _submit(client, request)
            source = _wait(client, source_id)
            app.state.manager.shutdown(wait=True)
            assert faults == [True]
            assert source["status"] == "failed", source
            assert "batch pointer outage" in source["error"]
            assert client.get(f"/jobs/{source_id}/model").status_code == 409
            manifests = _epoch_manifests(jobs, source_id)
            assert len(manifests) == 1
            manifest = json.loads(manifests[0].read_text(encoding="utf-8"))
            assert manifest["completed_epoch"] == 0
            assert manifest["completed_batches"] == 1
            preview = client.get(f"/jobs/{source_id}/checkpoint-validation")
            assert preview.status_code == 200, preview.text
            assert preview.json()["status"] == "files_verified", preview.json()
            assert preview.json()["checkpoint_eligibility"] == "not_fully_evaluated"
            if damage:
                (manifests[0].parent / manifest["checkpoint_file"]).write_bytes(b"corrupt-test-checkpoint")
            before = {p: p.read_bytes() for p in manifests[0].parent.iterdir()}

    app = create_app(jobs_dir=jobs)
    with TestClient(app) as client:
        response = client.post(f"/jobs/{source_id}/retry", json={"idempotency_key": "batch-reopen"})
        assert response.status_code == 202, response.text
        target_id = response.json()["job_id"]
        target = _wait(client, target_id)
        app.state.manager.shutdown(wait=True)
        if damage:
            assert target["status"] == "failed", target
            assert client.get(f"/jobs/{target_id}/model").status_code == 409
            events = client.get(f"/jobs/{target_id}/events").json()
            assert not [event for event in events if event["event"] == "epoch"]
            assert not _epoch_manifests(jobs, target_id)
            assert before == {p: p.read_bytes() for p in manifests[0].parent.iterdir()}
            return
        assert target["status"] == "succeeded", target.get("error")
        summary = target["summary"]
        assert summary["resume_status"] == "restored"
        assert summary["resumed_from_epoch"] == 0
        assert summary["resumed_from_batch"] == 1
        assert summary["resume_source_job_id"] == source_id
        stage = client.get(f"/jobs/{target_id}/stages").json()[0]
        assert stage["execution_runtime"]["executor"] == "node_process"
        assert stage["outputs"]["summary"]["resumed_from_batch"] == 1
        assert client.get(f"/jobs/{target_id}/model").status_code == 200
        assert not _epoch_manifests(jobs, target_id)
        assert before == {p: p.read_bytes() for p in manifests[0].parent.iterdir()}
        replay = client.post(f"/jobs/{source_id}/retry", json={"idempotency_key": "batch-reopen"})
        assert replay.status_code == 202, replay.text
        assert replay.json()["job_id"] == target_id
        assert replay.json()["idempotent_replay"] is True
