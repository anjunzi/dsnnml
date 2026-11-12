"""Shared real HTTP lifecycle assertions for one-epoch online CNN candidates."""

from threading import Event

from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _wait


def assert_source_race_case(client, parent, url, submit, root, monkeypatch):
    from dsnnml.service import online_candidate_admission as module

    prepare = module.prepare_reviewed_candidate
    path = root / "inputs.npz"
    original = path.read_bytes()
    def changed(*args):
        result = prepare(*args)
        path.write_bytes(b"changed after review before creation")
        return result
    try:
        with monkeypatch.context() as patch:
            patch.setattr(module, "prepare_reviewed_candidate", changed)
            result = client.post(url, json=submit)
        assert result.status_code == 409, result.text
        assert result.json()["error"]["code"] == "ONLINE_REVIEWED_DATA_CHANGED"
        assert len(client.get("/jobs").json()["jobs"]) == 1
    finally:
        path.write_bytes(original)
    assert client.get(f"/jobs/{parent}/model").content == (root / "model.onnx").read_bytes()


def assert_retry_case(client, parent, url, submit, root, monkeypatch):
    from dsnnml.service.order_repository import ProductionOrderRepository

    upsert = ProductionOrderRepository.upsert_run
    triggered = []
    def fail(repository, info):
        if info["job_id"] != parent and info["status"] == "succeeded" and not triggered:
            triggered.append(info["job_id"])
            raise OSError("injected online candidate final commit failure")
        return upsert(repository, info)
    with monkeypatch.context() as patch:
        patch.setattr(ProductionOrderRepository, "upsert_run", fail)
        accepted = client.post(url, json=submit)
        assert accepted.status_code == 202, accepted.text
        source = accepted.json()["job_id"]
        status = _wait(client, source)
        assert status["status"] == "failed", status
        assert triggered == [source]
        assert client.get(f"/jobs/{source}/model").status_code == 409
    jobs = root / "jobs"
    manifests = list((jobs / source / "checkpoints/in_progress").glob("*-resume.json"))
    assert len(manifests) == 1
    saved = client.app.state.manager.require_order_snapshot(source)
    source_checkpoint_files = {file: file.read_bytes() for file in manifests[0].parent.iterdir() if file.is_file()}
    source_model = (jobs / source / "onnx/blackbox_step.onnx").read_bytes()
    client.app.state.manager.shutdown(wait=True)
    with TestClient(create_app(jobs_dir=jobs)) as restarted:
        result = restarted.post(f"/jobs/{source}/retry", json={"idempotency_key": "online-retry", "reason": "fixture storage restored"})
        assert result.status_code == 202, result.text
        target = result.json()["job_id"]
        status = _wait(restarted, target)
        assert status["status"] == "succeeded", status
        assert status["summary"]["resumed_from_epoch"] == 1
        assert status["summary"]["resume_source_job_id"] == source
        assert not [event for event in restarted.get(f"/jobs/{target}/events").json() if event["event"] == "epoch"]
        assert restarted.app.state.manager.require_order_snapshot(target) == saved
        assert restarted.get(f"/jobs/{target}/model").content == source_model
        assert restarted.get(f"/jobs/{parent}/model").content == (root / "model.onnx").read_bytes()
        assert all(file.read_bytes() == raw for file, raw in source_checkpoint_files.items())


def assert_cancel_case(client, parent, url, submit, root, monkeypatch):
    from dsnnml.training.logger import TrainingLogger

    ready, release = Event(), Event()
    write = TrainingLogger.epoch
    def gated(logger, record):
        write(logger, record)
        ready.set()
        if not release.wait(30):
            raise RuntimeError("online cancellation fixture gate timed out")
    with monkeypatch.context() as patch:
        patch.setattr(TrainingLogger, "epoch", gated)
        accepted = client.post(url, json=submit)
        assert accepted.status_code == 202, accepted.text
        target = accepted.json()["job_id"]
        try:
            assert ready.wait(30)
            assert client.get(f"/jobs/{target}/model").status_code == 409
            canceled = client.post(f"/jobs/{target}/cancel", json={"reason": "online CPU acceptance"})
            assert canceled.status_code in (200, 202), canceled.text
        finally:
            release.set()
        assert _wait(client, target)["status"] == "canceled"
    assert client.get(f"/jobs/{target}/model").status_code == 409
    assert client.get(f"/jobs/{target}/card").status_code == 409
    assert client.post(f"/jobs/{target}/retry", json={}).status_code == 409
    receipt = client.app.state.manager.require_order_snapshot(target)["data_bindings"]["cnn.training_data"]["metadata"]["online_review_receipt"]
    assert receipt["scope"] == "audit_only_not_authorization" and not receipt["auto_publish"]
    assert client.get(f"/jobs/{parent}/model").content == (root / "model.onnx").read_bytes()
