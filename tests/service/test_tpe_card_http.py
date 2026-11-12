"""Committed TPE cards, not phase artifacts, are exposed after restart."""

import json
import os

import pytest
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_query import _pending


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
def test_real_completed_card_and_status_survive_restart_without_mutation(tmp_path, monkeypatch):
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        repo, root = _pending(tmp_path)
        manager = app.state.manager
        manager._enqueue_run(repo.get_run(root.name), repo.get_run_with_order(root.name)["order"], reserved=True)
        with manager._lock:
            future = manager._futures[root.name]
        future.result(timeout=180)
        final = repo.get_run(root.name)
        assert final["status"] == "succeeded"
        expected = final["tpe_completion"]["evidence"]["final_card"]
        files = _files(root)
        # The phase replica is intentionally not overwritten by outer success.
        assert json.loads((root / "status.json").read_bytes())["status"] == "running"
        response = client.get("/jobs/" + root.name + "/card")
        assert response.status_code == 200 and response.json() == expected
        assert response.json()["acceptance"] == final["acceptance"]
        assert _files(root) == files
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        assert client.get("/jobs/" + root.name).json()["status"] == "succeeded"
        assert client.get("/jobs").json()["jobs"][0]["status"] == "succeeded"
        assert client.get("/jobs/" + root.name + "/card").json() == expected
        assert _files(root) == files and repo.get_run(root.name) == final
        for path in (root / "tpe-completion" / "card.json", root / "card.json"):
            raw = path.read_bytes()
            path.write_text("{}")
            damaged = _files(root)
            response = client.get("/jobs/" + root.name + "/card")
            assert response.status_code == 409 and "JOB_ARTIFACTS_INVALID" in response.text
            assert _files(root) == damaged and repo.get_run(root.name) == final
            path.write_bytes(raw)
        manager = app.state.manager
        model = manager.model_path(root.name)
        model_bytes = model.read_bytes()
        response = client.get("/jobs/" + root.name + "/model")
        assert response.status_code == 200 and response.content == model_bytes
        assert "cnn_regressor.onnx" in response.headers["content-disposition"]
        model.write_bytes(b"corrupted-model")
        response = client.get("/jobs/" + root.name + "/model")
        assert response.status_code == 409 and "JOB_ARTIFACTS_INVALID" in response.text
        model.write_bytes(model_bytes)
        original = manager.open_verified_tpe_model
        streams = []

        def replace_after_verification(job_id):
            stream = original(job_id)
            streams.append(stream)
            model.write_bytes(b"replaced-after-verification")
            return stream

        monkeypatch.setattr(manager, "open_verified_tpe_model", replace_after_verification)
        response = client.get("/jobs/" + root.name + "/model")
        assert response.status_code == 200 and response.content == model_bytes
        assert streams and all(stream.closed for stream in streams)
        model.write_bytes(model_bytes)
        assert _files(root) == files and repo.get_run(root.name) == final
        for artifact, path in (("fmu", root / "fmu/model.fmu"), ("bundle", manager.bundle_path(root.name))):
            path.parent.mkdir(exist_ok=True)
            path.write_bytes(b"unregistered artifact")
            assert client.get("/jobs/" + root.name + "/" + artifact).status_code == 404


def test_running_tpe_card_cannot_expose_phase_artifact(tmp_path):
    app = create_app(jobs_dir=tmp_path)
    with TestClient(app) as client:
        repo, root = _pending(tmp_path)
        (root / "card.json").write_text('{"phase_only": true}')
        assert app.state.manager.get_card(root.name) is None
        response = client.get("/jobs/" + root.name + "/card")
        assert response.status_code == 409 and "JOB_ARTIFACTS_UNAVAILABLE" in response.text
        assert client.get("/jobs/" + root.name + "/model").status_code == 409


@pytest.mark.parametrize("fault", ["verification", "write", "authority"])
def test_download_verification_failure_closes_private_stream(tmp_path, monkeypatch, fault):
    import tempfile

    app = create_app(jobs_dir=tmp_path)
    manager = app.state.manager
    streams = []
    verifications = []
    factory = tempfile.SpooledTemporaryFile

    def capture(*args, **kwargs):
        stream = factory(*args, **kwargs)
        streams.append(stream)
        if fault == "write":
            def fail_write(*args):
                raise OSError("simulated temporary disk failure")
            stream.write = fail_write
        return stream

    def reject(*args, **kwargs):
        verifications.append(True)
        raise ValueError("completion rejected")

    try:
        repo, root = _pending(tmp_path)
        path = manager.model_path(root.name)
        path.parent.mkdir()
        path.write_bytes(b"synthetic stream-cleanup fixture")
        # Unit-only state injection: this test never proves a successful model.
        monkeypatch.setattr(manager, "get", lambda _: {"status": "succeeded", "internal_execution_contract": "cnn-tpe-order-v1"})
        monkeypatch.setattr(tempfile, "SpooledTemporaryFile", capture)
        if fault != "authority":
            # Inject at the current contract-dispatch seam. The authority case
            # retains the real repository check despite the stubbed manager view.
            monkeypatch.setattr("dsnnml.service.tpe_manager.load_owned_completion", reject)
        expected = {"verification": "completion rejected", "write": "simulated temporary disk failure",
                    "authority": "TPE read requires committed success"}[fault]
        with pytest.raises((ValueError, OSError), match=expected):
            manager.open_verified_tpe_model(root.name)
        assert len(streams) == 1 and streams[0].closed
        assert verifications == ([True] if fault == "verification" else [])
    finally:
        manager.shutdown()
