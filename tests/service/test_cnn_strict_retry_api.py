"""Explicit CNN retries reject invalid progress without optimizer updates."""
import hashlib
import json

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.test_cnn_api import _dataset, _request, _wait
from tests.service.test_cnn_design import apply_definition
from tests.service.test_cnn_resume import (
    _context,
    _data,
    _interrupted,
    _reject_without_updates,
    _store,
)
from tests.service.test_cnn_resume_api import _inline_runner


def _files(root):
    return {str(p.relative_to(root)): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["missing", "digest"])
def test_invalid_direct_source_does_not_fall_back_to_another_indexed_run(tmp_path, monkeypatch, fault):
    data = _data(tmp_path / "data.npz")
    source = _context(tmp_path / "source", data)
    _interrupted(source, point="cnn_epoch_complete", occurrence=1)
    alternative = _context(tmp_path / "alternative", data)
    _interrupted(alternative, point="cnn_epoch_complete", occurrence=1)
    store = _store(source)
    if fault == "missing":
        store.manifest_path.rename(tmp_path / "retained-source-pointer.json")
    else:
        pointer = json.loads(store.manifest_path.read_text(encoding="utf-8"))
        pointer["sha256"] = "0" * 64
        store.manifest_path.write_text(json.dumps(pointer), encoding="utf-8")
    alternative_before = _files(alternative.runtime.local_workspace())
    _reject_without_updates(_context(tmp_path / "target", data, source="source"), monkeypatch)
    assert _files(alternative.runtime.local_workspace()) == alternative_before


@pytest.mark.parametrize("custom,fault,worker", [
    (False, "none", False), (False, "missing", False), (False, "digest", False),
    (False, "identity", False), (False, "adam", False), (False, "model", False),
    (False, "rng", False), (True, "none", False), (True, "adam", False),
    pytest.param(False, "none", True, id="worker-valid"),
    pytest.param(False, "adam", True, id="worker-invalid-adam"),
])
def test_explicit_retry_preserves_source_and_never_retrains_final_epoch(
    tmp_path, monkeypatch, custom, fault, worker,
):
    monkeypatch.setattr(torch.cuda, "is_available", lambda: False)
    path, jobs = tmp_path / "grids.npz", tmp_path / "jobs"
    _dataset(path)
    request = _request(path)
    parameters = request["recipe_snapshot"]["nodes"][0]["parameters"]
    parameters["epochs"] = 1
    if custom:
        apply_definition(parameters)

    def failed_export(*args, **kwargs):
        raise OSError("strict retry fixture export failure")

    # A default worker retry needs a genuinely supervised source. An inline
    # fixture has no durable launch/stop authority and must remain ineligible.
    from tests.service.ordinary_failure_boundary import runner
    app = create_app(jobs_dir=jobs, runner=runner('cnn_export') if worker else _inline_runner())
    with TestClient(app) as client:
        with monkeypatch.context() as patch:
            patch.setattr(torch.onnx, "export", failed_export)
            response = client.post("/production-orders", json=request)
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            failed = _wait(client, source)
            app.state.manager.shutdown(wait=True)
            assert failed["status"] == "failed", failed
            assert "strict retry fixture export failure" in failed["error"]

    if worker:
        from dsnnml.service import ordinary_process_authority as ordinary
        from dsnnml.service.order_repository import ProductionOrderRepository
        saved = ProductionOrderRepository(jobs).get_run(source)
        authority = saved[ordinary.FIELD]
        assert authority['returned'] is True
        assert authority['processes']
        assert all(p['state'] == 'stopped' for p in authority['processes'].values())

    directory = jobs / source / "checkpoints/in_progress"
    manifests = list(directory.glob("*-resume.json"))
    assert len(manifests) == 1
    pointer = manifests[0]
    manifest = json.loads(pointer.read_text(encoding="utf-8"))
    assert manifest["completed_epoch"] == 1
    checkpoint = directory / manifest["checkpoint_file"]
    # Faults only modify this test's newly created source, never historical Runs.
    if fault == "missing":
        pointer.rename(tmp_path / "retained-original-pointer.json")
    elif fault == "digest":
        manifest["sha256"] = "0" * 64
        pointer.write_text(json.dumps(manifest), encoding="utf-8")
    elif fault != "none":
        payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
        if fault == "identity":
            payload["training_fingerprint"] = "0" * 64
        elif fault == "adam":
            next(iter(payload["optimizer_state_dict"]["state"].values()))["step"].add_(1)
        elif fault == "model":
            next(iter(payload["model_state_dict"].values())).fill_(float("nan"))
        elif fault == "rng":
            payload["torch_rng_state"] = torch.zeros(3, dtype=torch.uint8)
        else:
            raise AssertionError(fault)
        torch.save(payload, checkpoint)
        manifest.update(size_bytes=checkpoint.stat().st_size,
                        sha256=hashlib.sha256(checkpoint.read_bytes()).hexdigest())
        pointer.write_text(json.dumps(manifest), encoding="utf-8")
    before = _files(jobs / source)
    updates = []

    def forbidden_step(*args, **kwargs):
        updates.append(True)
        raise AssertionError("explicit retry attempted a fresh optimizer update")

    app = create_app(jobs_dir=jobs) if worker else create_app(jobs_dir=jobs, runner=_inline_runner())
    with TestClient(app) as client:
        body = {"idempotency_key": "strict-retry", "reason": "fixture recovery"}
        preview = client.post(f"/jobs/{source}/retry/validate", json=body)
        assert preview.status_code == 200, preview.text
        if worker:
            assert preview.json()['eligible'], preview.text
        with monkeypatch.context() as patch:
            patch.setattr(torch.optim.Adam, "step", forbidden_step)
            response = client.post(f"/jobs/{source}/retry", json=body)
            assert response.status_code == 202, response.text
            target = response.json()["job_id"]
            result = _wait(client, target)
            app.state.manager.shutdown(wait=True)
        events = client.get(f"/jobs/{target}/events").json()
        if worker:
            # Parent monkeypatches do not reach the worker; its actual failure,
            # events and stage runtime independently prove the worker boundary.
            stages = client.get(f"/jobs/{target}/stages").json()
            assert stages[0]["execution_runtime"]["executor"] == "node_process"
        assert not updates
        assert not [event for event in events if event["event"] == "epoch"]
        assert _files(jobs / source) == before
        if fault == "none":
            assert result["status"] == "succeeded", result
            assert result["summary"]["resumed_from_epoch"] == 1
            assert client.get(f"/jobs/{target}/model").status_code == 200
        else:
            assert result["status"] == "failed", result
            assert "checkpoint" in result["error"].lower(), result
            assert client.get(f"/jobs/{target}/model").status_code == 409
