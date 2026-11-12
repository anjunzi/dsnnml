"""Batch cancellation and bounded file rejection without any fresh fallback."""

import json
from threading import Event

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_cnn_api import _wait
from tests.service.test_cnn_temporal_api import inline_runner
from tests.service.test_cnn_temporal_api import request_body as request_body  # noqa: F401
from tests.service.test_cnn_temporal_batch_training import OPTIONS
from tests.service.test_cnn_temporal_source import files
from tests.service.test_cnn_temporal_source import trained_source as trained_source  # noqa: F401


@pytest.mark.parametrize("mode", ["cancel", "corrupt", "missing"])
def test_batch_lifecycle(trained_source, request_body, monkeypatch, mode):  # noqa: F811
    request_body["recipe_snapshot"]["nodes"][1]["parameters"] = dict(OPTIONS, checkpoint_interval_batches=1)
    parent_before = files(trained_source)
    ready, release = Event(), Event()
    save = RunCheckpointStore.save
    def stop(self, payload, **kwargs):
        result = save(self, payload, **kwargs)
        if self.node_id == "cnn_temporal_lstm" and kwargs.get("completed_batches") == 1:
            if mode != "cancel":
                raise OSError("test CNN first batch saved")
            ready.set()
            if not release.wait(20):
                raise TimeoutError("test cancellation not released")
        return result
    with TestClient(create_app(jobs_dir=trained_source.parent, runner=inline_runner())) as client:
        with monkeypatch.context() as patch:
            patch.setattr(RunCheckpointStore, "save", stop)
            response = client.post("/production-orders", json=request_body)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            if mode == "cancel":
                try:
                    assert ready.wait(15)
                    response = client.post(f"/jobs/{source}/cancel", json={"reason": "CNN batch acceptance"})
                    assert response.status_code in (200, 202), response.text
                finally:
                    release.set()
            status = _wait(client, source)
            assert status["status"] == ("canceled" if mode == "cancel" else "failed"), status
        assert client.get(f"/jobs/{source}/model").status_code == 409
        assert client.get(f"/jobs/{source}/card").status_code == 409
        root = trained_source.parent / source
        if mode == "cancel":
            stages = client.get(f"/jobs/{source}/stages").json()
            stage = next(item for item in stages if item["node_id"] == "lstm")
            assert stage["cancel_safe_point"] == "cnn_temporal_train_batch_complete"
        else:
            progress = root / "cnn_temporal_training"
            manifest_path, = progress.glob("*-resume.json")
            if mode == "corrupt":
                manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
                (progress / manifest["checkpoint_file"]).write_bytes(b"test-owned corrupt CNN progress")
            else:
                manifest_path.rename(manifest_path.with_suffix(".test-hidden"))
        before = files(root)
        monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("rejected source must not train"))
        jobs_before = client.get("/jobs").json()
        reply = client.post(f"/jobs/{source}/retry", json={})
        assert reply.status_code == 409, reply.text
        assert client.get("/jobs").json() == jobs_before
        assert files(root) == before and files(trained_source) == parent_before
