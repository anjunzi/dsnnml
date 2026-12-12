"""Strict ordinary epoch retry through approved HTTP, real owned processes."""
import hashlib
import json
import os
from pathlib import Path

import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from tests.service.checkpoint_storage_fault import supervised_storage_fault_runner
from tests.service.test_anomaly_api import _dataset, _request, _wait
from tests.service.test_anomaly_resume_api import _submit


def files(root):
    return {p.relative_to(root).as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
            for p in root.rglob("*") if p.is_file()}


def resign_nan_model(backup, manifest, evidence_dir):
    """Only synthetic source files; preserve exact originals outside the Run."""
    value = json.loads(backup.read_text(encoding="utf-8"))
    name = value["checkpoint_file"]
    assert Path(name).name == name
    checkpoint = manifest.parent / name
    original = checkpoint.read_bytes()
    preserved = evidence_dir / "original-checkpoint.pt"
    preserved.write_bytes(original)
    payload = torch.load(checkpoint, map_location="cpu", weights_only=True)
    state = payload.get("candidate_state", payload)["model_state_dict"]
    tensor = next(v for v in state.values() if v.is_floating_point() and v.numel())
    tensor.reshape(-1)[0] = float("nan")
    torch.save(payload, checkpoint)
    raw = checkpoint.read_bytes()
    value.update(size_bytes=len(raw), sha256=hashlib.sha256(raw).hexdigest())
    manifest.write_text(json.dumps(value), encoding="utf-8")
    return checkpoint, preserved


@pytest.mark.parametrize("damage", ["missing", "malformed", "nan_model"])
def test_anomaly_invalid_declared_epoch_cannot_use_newer_global_progress(tmp_path, damage):
    data = tmp_path / "windows.npz"
    _dataset(data)
    request = _request(data)
    request["recipe_snapshot"]["nodes"][0]["parameters"]["epochs"] = 3
    jobs = tmp_path / "jobs"
    fault = tmp_path / "storage-fault.txt"
    fault.write_text("2", encoding="ascii")
    with TestClient(create_app(jobs_dir=jobs, runner=supervised_storage_fault_runner(fault))) as client:
        source = _submit(client, request)
        assert _wait(client, source)["status"] == "failed"
        fault.write_text("3", encoding="ascii")
        alternative = _submit(client, request)
        assert _wait(client, alternative)["status"] == "failed"
        events = client.get(f"/jobs/{alternative}/events").json()
        assert next(e for e in events if e["event"] == "run_start")["resumed_from_epoch"] == 1
    original = files(jobs / source)
    alternative_before = files(jobs / alternative)
    manifests = list((jobs / source / "checkpoints/in_progress").glob("*-resume.json"))
    assert len(manifests) == 1
    manifest = manifests[0]
    backup = tmp_path / "source-manifest-preserved.json"
    manifest.rename(backup)  # Test-owned bytes only; restored even on failure.
    changed_checkpoint = None
    if damage == "malformed":
        manifest.write_bytes(b"{")
    elif damage == "nan_model":
        changed_checkpoint = resign_nan_model(backup, manifest, tmp_path)
    try:
        with TestClient(create_app(jobs_dir=jobs)) as client:
            if damage == "nan_model":
                report = client.get(f"/jobs/{source}/checkpoint-validation")
                assert report.status_code == 200 and report.json()["status"] == "files_verified", report.text
            response = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "missing-source"})
            assert response.status_code == 202, response.text
            retry = response.json()["job_id"]
            result = _wait(client, retry)
            assert result["status"] == "failed", result
            reason = {"missing": "manifest_not_found", "malformed": "manifest_unreadable",
                      "nan_model": "checkpoint_state_invalid"}[damage]
            assert "anomaly explicit resume rejected: " + reason in result["error"]
            events = client.get(f"/jobs/{retry}/events").json()
            assert not [e for e in events if e["event"] in {"epoch", "run_start"}]
            assert client.get(f"/jobs/{retry}/model").status_code == 409
            assert client.get(f"/jobs/{source}").json()["status"] == "failed"
            assert files(jobs / alternative) == alternative_before
    finally:
        if damage != "missing" and manifest.exists():
            manifest.rename(tmp_path / "malformed-source-evidence.json")
        if changed_checkpoint:
            checkpoint, preserved = changed_checkpoint
            checkpoint.rename(tmp_path / "invalid-checkpoint-evidence.pt")
            preserved.rename(checkpoint)
        assert not manifest.exists()
        backup.rename(manifest)
    assert files(jobs / source) == original


@pytest.mark.parametrize("damage", ["missing", "malformed", "nan_model"])
def test_temporal_candidate_invalid_epoch_is_not_a_pretraining_retry(tmp_path, monkeypatch, damage):
    from tests.service.test_temporal_candidate_api import body, inline_runner, parent_job
    from tests.service.test_temporal_field_api import wait

    jobs = tmp_path / "jobs"
    with TestClient(create_app(jobs_dir=jobs, runner=inline_runner())) as client:
        parent = parent_job(client, tmp_path)
        parent_before = files(jobs / parent)
        original_replace = os.replace

        def fail_native_publish(source, destination, *args, **kwargs):
            if Path(destination).name == "model.pt":
                raise OSError("injected candidate native artifact storage failure")
            return original_replace(source, destination, *args, **kwargs)

        with monkeypatch.context() as fault:
            fault.setattr(os, "replace", fail_native_publish)
            response = client.post(f"/jobs/{parent}/candidates", json=body(tmp_path, assessment=False))
            assert response.status_code == 202, response.text
            source = response.json()["job_id"]
            result = wait(client, source)
            assert result["status"] == "failed", result
            assert "injected candidate native artifact storage failure" in result["error"]
        events = client.get(f"/jobs/{source}/events").json()
        assert [e["epoch"] for e in events if e["event"] == "epoch"] == [1, 2]
        before = files(jobs / source)
        manifests = list((jobs / source / "checkpoints/in_progress").glob("*-resume.json"))
        assert len(manifests) == 1
        manifest = manifests[0]
        backup = tmp_path / "candidate-manifest-preserved.json"
        manifest.rename(backup)
        changed_checkpoint = None
        if damage == "malformed":
            manifest.write_bytes(b"{")
        elif damage == "nan_model":
            changed_checkpoint = resign_nan_model(backup, manifest, tmp_path)
        try:
            response = client.post(f"/jobs/{source}/retry", json={"idempotency_key": "missing-candidate-epoch"})
            assert response.status_code == 202, response.text
            retry = response.json()["job_id"]
            result = wait(client, retry)
            assert result["status"] == "failed", result
            if damage == "nan_model":
                assert "invalid temporal candidate model tensor" in result["error"], result["error"]
            else:
                reason = "manifest_not_found" if damage == "missing" else "manifest_unreadable"
                assert "temporal candidate source epoch failed integrity: " + reason in result["error"]
            events = client.get(f"/jobs/{retry}/events").json()
            assert not [e for e in events if e["event"] == "epoch"]
            assert client.get(f"/jobs/{retry}/model").status_code == 409
            assert files(jobs / parent) == parent_before
        finally:
            if damage != "missing" and manifest.exists():
                manifest.rename(tmp_path / "malformed-candidate-evidence.json")
            if changed_checkpoint:
                checkpoint, preserved = changed_checkpoint
                checkpoint.rename(tmp_path / "invalid-checkpoint-evidence.pt")
                preserved.rename(checkpoint)
            assert not manifest.exists()
            backup.rename(manifest)
        assert files(jobs / source) == before
