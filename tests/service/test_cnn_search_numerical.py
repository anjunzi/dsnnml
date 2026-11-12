"""Real failed source + numerical-only rejection; <=2 epoch source configuration."""

import hashlib
import io
import json
import os
import subprocess

import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch

from dsnnml.service.cnn_search_exit_authority import inspect_hpo_recovery_files
from tests.service.test_cnn_search_exit_authority import owned_failure  # noqa: F401

pytestmark = pytest.mark.skipif(os.name != "nt", reason="owned Windows Job source")


def test_observation_never_updates_exports_or_changes_rng(owned_failure, monkeypatch, tmp_path):  # noqa: F811
    from dsnnml.service.cnn_search_numerical import inspect_numerical

    _, manager, source = owned_failure
    root = manager._job_dir(source)
    before = {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}
    rng = torch.get_rng_state().clone()
    def forbidden(*args, **kwargs):
        pytest.fail("numerical observation must never train/export/save")
    monkeypatch.setattr(torch.optim.Adam, "step", forbidden)
    monkeypatch.setattr(torch.Tensor, "backward", forbidden)
    monkeypatch.setattr(torch.onnx, "export", forbidden)
    monkeypatch.setattr(torch, "save", forbidden)
    evidence = inspect_hpo_recovery_files(manager._orders, manager.jobs_dir, source)
    result = inspect_numerical(manager._orders, manager.jobs_dir, source, evidence, tmp_path)
    assert result["numerical_status"] == "verified" and not result["recovery_authorized"]
    assert result["checked_trials"][0]["completed_batches"] == 1
    assert torch.equal(rng, torch.get_rng_state())
    assert before == {str(p): p.read_bytes() for p in root.rglob("*") if p.is_file()}


@pytest.mark.parametrize("fault", ["nan_weight", "optimizer_step"])
def test_resealed_bytes_do_not_bypass_numerical_admission(owned_failure, monkeypatch, fault):  # noqa: F811
    client, manager, source = owned_failure
    root = manager._job_dir(source)
    attempt = next((root / "hpo").iterdir())
    journal_path = attempt / "search-state.json"
    journal = json.loads(journal_path.read_bytes())
    pointer = journal["active_checkpoint"]["checkpoint_pointer"]
    manifest_path = attempt / pointer["path"]
    payload_path = manifest_path.parent / pointer["manifest"]["checkpoint_file"]
    receipt_path = attempt / "supervised-exit.json"
    saved = {p: p.read_bytes() for p in (journal_path, manifest_path, payload_path, receipt_path)}
    payload = torch.load(io.BytesIO(saved[payload_path]), weights_only=True)
    if fault == "nan_weight":
        next(iter(payload["model_state_dict"].values())).view(-1)[0] = float("nan")
    else:
        next(iter(payload["optimizer_state_dict"]["state"].values()))["step"].add_(1)
    data = io.BytesIO()
    torch.save(payload, data)
    body = data.getvalue()
    manifest = pointer["manifest"]
    manifest.update(size_bytes=len(body), sha256=hashlib.sha256(body).hexdigest())
    manifest_bytes = json.dumps(manifest).encode()
    pointer.update(size_bytes=len(manifest_bytes), sha256=hashlib.sha256(manifest_bytes).hexdigest())
    journal_bytes = json.dumps(journal).encode()
    receipt = json.loads(saved[receipt_path])
    receipt.update(journal_size_bytes=len(journal_bytes), journal_sha256=hashlib.sha256(journal_bytes).hexdigest())
    jobs = client.get("/jobs").json()
    def forbidden(*args, **kwargs):
        pytest.fail("bad numerical state must not enqueue")
    monkeypatch.setattr(manager, "_enqueue_run", forbidden)
    try:
        payload_path.write_bytes(body)
        manifest_path.write_bytes(manifest_bytes)
        journal_path.write_bytes(journal_bytes)
        receipt_path.write_text(json.dumps(receipt))
        # This is deliberately consistent at the byte layer, not a signature.
        assert inspect_hpo_recovery_files(manager._orders, manager.jobs_dir, source)["checkpoint_window_status"] == "verified"
        preview = client.post(f"/jobs/{source}/retry/validate", json={}).json()
        assert not preview["eligible"] and preview["issues"][0]["code"] == "HPO_RECOVERY_NOT_READY"
        actual = client.post(f"/jobs/{source}/retry", json={})
        assert actual.status_code == 409, actual.text
        assert client.get("/jobs").json() == jobs
    finally:
        for path, content in saved.items():
            path.write_bytes(content)


def test_numerical_timeout_does_not_register_or_enqueue(owned_failure, monkeypatch):  # noqa: F811
    from dsnnml.service import cnn_search_preview

    client, manager, source = owned_failure
    def timeout(*args, **kwargs):
        raise subprocess.TimeoutExpired("test-numerical", 45)
    def forbidden(*args, **kwargs):
        pytest.fail("timed-out preview must not enqueue")
    monkeypatch.setattr(cnn_search_preview.subprocess, "run", timeout)
    monkeypatch.setattr(manager, "_enqueue_run", forbidden)
    jobs = client.get("/jobs").json()
    assert client.post(f"/jobs/{source}/retry", json={}).status_code == 409
    assert client.get("/jobs").json() == jobs


@pytest.mark.parametrize("fault", ["dataset", "implementation"])
def test_source_identity_rechecked_before_admission(owned_failure, monkeypatch, fault):  # noqa: F811
    from dsnnml.domain.artifacts import ArtifactRef

    client, manager, source = owned_failure
    attempt = next((manager._job_dir(source) / "hpo").iterdir())
    journal_path, receipt_path = attempt / "search-state.json", attempt / "supervised-exit.json"
    order = manager.require_order_snapshot(source)
    artifact = ArtifactRef.from_value(next(iter(order["data_bindings"].values())))
    path = artifact.local_path(verify_checksum=False)
    saved = {p: p.read_bytes() for p in (journal_path, receipt_path, path)}
    jobs = client.get("/jobs").json()
    def forbidden(*args, **kwargs):
        pytest.fail("identity mismatch must not enqueue")
    monkeypatch.setattr(manager, "_enqueue_run", forbidden)
    try:
        if fault == "dataset":
            path.write_bytes(saved[path] + b"changed")
        else:
            journal = json.loads(saved[journal_path])
            journal["search_identity"]["implementation"]["cnn_execution.py"] = "0" * 64
            raw = json.dumps(journal).encode()
            receipt = json.loads(saved[receipt_path])
            receipt.update(journal_size_bytes=len(raw), journal_sha256=hashlib.sha256(raw).hexdigest())
            journal_path.write_bytes(raw)
            receipt_path.write_text(json.dumps(receipt))
        assert inspect_hpo_recovery_files(manager._orders, manager.jobs_dir, source)["checkpoint_window_status"] == "verified"
        result = client.post(f"/jobs/{source}/retry", json={})
        assert result.status_code == 409, result.text
        assert result.json()["error"]["code"] == "HPO_RECOVERY_NOT_READY"
        assert client.get("/jobs").json() == jobs
    finally:
        for filename, raw in saved.items():
            filename.write_bytes(raw)
