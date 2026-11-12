import hashlib
import json
from pathlib import Path

import pytest
import torch

from dsnnml.service import checkpoint_validation as preview
from dsnnml.service.checkpoint_integrity import MANIFEST_LIMIT, inspect_checkpoint
from dsnnml.training.resume_checkpoint import RunCheckpointStore
from tests.service.test_retry_validation import failed_client  # noqa: F401


def _files(root, component="LSTMBlackbox", node_id="network"):
    fingerprint = "a" * 64
    store = RunCheckpointStore(root / "checkpoints" / "in_progress", component=component,
                               node_id=node_id, execution_fingerprint=fingerprint)
    generation = store.save({"weight": torch.ones(2)}, completed_epoch=1)
    stage_id = "train"
    name = hashlib.sha256(f"{stage_id}\0{node_id}".encode()).hexdigest()[:20]
    stage_root = root / "stages"
    stage_root.mkdir(exist_ok=True)
    stage_path = stage_root / f"{name}.json"
    stage_path.write_text(json.dumps({"stage_id": stage_id, "node_id": node_id,
                                     "component": component, "execution_fingerprint": fingerprint}))
    order = {"recipe_snapshot": {"nodes": [{"component": component, "node_id": node_id, "parameters": {}}]}}
    return store, generation, stage_path, order


def _report(root, order):
    return preview.checkpoint_validation_report({"job_id": root.name, "status": "failed"}, order, root)


def _snapshot(root):
    return {str(path.relative_to(root)): path.read_bytes() for path in root.rglob("*") if path.is_file()}


def test_verified_files_are_not_a_restore_guarantee_and_do_not_load_or_write(tmp_path, monkeypatch):
    store, _, _, order = _files(tmp_path)
    before = _snapshot(tmp_path)
    def forbidden(*args, **kwargs):
        pytest.fail("preview must not load Torch, restore or clear checkpoints")
    monkeypatch.setattr(torch, "load", forbidden)
    monkeypatch.setattr(RunCheckpointStore, "restore", forbidden)
    monkeypatch.setattr(RunCheckpointStore, "clear", forbidden)
    report = _report(tmp_path, order)
    assert report["status"] == "files_verified"
    assert report["checkpoint_eligibility"] == "not_fully_evaluated"
    assert "checkpoint_payload" in report["pending_checks"]
    assert "global_checkpoint_index" in report["excluded_scopes"]
    assert str(store.root) not in json.dumps(report)
    assert _snapshot(tmp_path) == before


@pytest.mark.parametrize("change,reason", [
    ({"sha256": "0" * 64}, "checkpoint_digest_mismatch"),
    ({"size_bytes": True}, "checkpoint_size_mismatch"),
    ({"checkpoint_file": "../external.pt"}, "checkpoint_name_invalid"),
    ({"execution_fingerprint": "b" * 64}, "execution_fingerprint_mismatch"),
    ({"node_id": "another"}, "node_id_mismatch"),
    ({"kind": "inference_snapshot"}, "kind_mismatch"),
])
def test_preview_and_runtime_reject_the_same_file_fault(tmp_path, change, reason):
    store, _, _, order = _files(tmp_path)
    manifest = json.loads(store.manifest_path.read_text())
    manifest.update(change)
    store.manifest_path.write_text(json.dumps(manifest))
    before = _snapshot(tmp_path)
    report = _report(tmp_path, order)
    assert report["nodes"][0]["status"] == "rejected"
    assert report["nodes"][0]["reason"] == reason
    assert store.load(store.root) == (None, reason)
    assert _snapshot(tmp_path) == before


def test_manifest_read_is_bounded(tmp_path):
    store, _, _, order = _files(tmp_path)
    store.manifest_path.write_bytes(b" " * (MANIFEST_LIMIT + 1))
    assert _report(tmp_path, order)["nodes"][0]["reason"] == "manifest_too_large"
    assert store.load(store.root) == (None, "manifest_too_large")


def test_missing_source_creates_no_directories(tmp_path):
    _, _, _, order = _files(tmp_path / "source")
    empty = tmp_path / "empty"
    empty.mkdir()
    report = _report(empty, order)
    assert report["nodes"][0]["status"] == "not_checked"
    assert list(empty.iterdir()) == []


def test_missing_generation_and_missing_manifest_are_distinct(tmp_path):
    store, generation, _, order = _files(tmp_path)
    generation.unlink()
    assert _report(tmp_path, order)["nodes"][0]["status"] == "rejected"
    store.manifest_path.unlink()
    report = _report(tmp_path, order)
    assert report["nodes"][0]["status"] == "not_found"
    assert report["status"] == "incomplete"


@pytest.mark.parametrize("budget", ["bytes", "time", "entries"])
def test_budget_returns_partial_report_without_changes(tmp_path, monkeypatch, budget):
    _, _, _, order = _files(tmp_path)
    monkeypatch.setattr(preview, {"bytes": "MAX_BYTES", "time": "MAX_SECONDS", "entries": "MAX_ENTRIES"}[budget], 0)
    before = _snapshot(tmp_path)
    report = _report(tmp_path, order)
    assert report["status"] == "incomplete"
    assert report["issues"][0]["code"] == "CHECKPOINT_VALIDATION_BUDGET"
    assert _snapshot(tmp_path) == before
    assert preview._SLOT.acquire(blocking=False)
    preview._SLOT.release()


def test_hpo_is_explicitly_excluded(tmp_path):
    _, _, _, order = _files(tmp_path, "CNNFieldEncoder")
    order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"] = {}
    report = _report(tmp_path, order)
    assert report["nodes"][0]["reason"] == "hpo_candidates_excluded"
    assert report["status"] == "incomplete"


def test_original_stage_identity_is_required(tmp_path):
    _, _, stage_path, order = _files(tmp_path)
    stage = json.loads(stage_path.read_text())
    stage["component"] = "CNNFieldEncoder"
    stage_path.write_text(json.dumps(stage))
    assert _report(tmp_path, order)["nodes"][0]["reason"] == "stage_identity_unavailable"


def test_file_digest_cannot_prove_a_loadable_training_payload(tmp_path):
    store, generation, _, order = _files(tmp_path)
    generation.write_bytes(b"not a torch training checkpoint")
    manifest = json.loads(store.manifest_path.read_text())
    manifest.update(size_bytes=generation.stat().st_size,
                    sha256=hashlib.sha256(generation.read_bytes()).hexdigest())
    store.manifest_path.write_text(json.dumps(manifest))
    assert _report(tmp_path, order)["status"] == "files_verified"
    assert store.load(store.root) == (None, "checkpoint_load_failed")


@pytest.mark.parametrize("status", ["pending", "running", "canceling", "canceled", "succeeded"])
def test_non_failed_job_does_not_inspect_files(tmp_path, monkeypatch, status):
    def forbidden(*args, **kwargs):
        pytest.fail("non-failed run must not inspect files")
    monkeypatch.setattr(preview, "read_manifest", forbidden)
    report = preview.checkpoint_validation_report({"job_id": "run", "status": status}, {}, tmp_path)
    assert report["status"] == "not_checked"
    assert report["issues"][0]["code"] == "JOB_NOT_RETRYABLE"


def test_busy_does_not_wait(tmp_path):
    _, _, _, order = _files(tmp_path)
    assert preview._SLOT.acquire(blocking=False)
    try:
        report = _report(tmp_path, order)
        assert report["issues"][0]["code"] == "CHECKPOINT_VALIDATION_BUSY"
    finally:
        preview._SLOT.release()


@pytest.mark.parametrize("prefixed", [False, True])
def test_redirected_generation_is_rejected(tmp_path, monkeypatch, prefixed):
    from dsnnml._paths import io_path, plain_path

    store, generation, _, _ = _files(tmp_path)
    original = Path.resolve
    redirected = []
    def resolve(path, *args, **kwargs):
        if plain_path(path) == plain_path(generation):
            redirected.append(path)
            return tmp_path / "outside.pt"
        return original(path, *args, **kwargs)
    monkeypatch.setattr(Path, "resolve", resolve)
    result = inspect_checkpoint(io_path(store.root) if prefixed else store.root,
                                store.component, store.node_id, store.execution_fingerprint)
    assert redirected, "redirect injection did not reach the checkpoint path"
    assert result[2] == "checkpoint_missing_or_external"


def test_api_reads_authoritative_order_without_creating_jobs(failed_client, monkeypatch):  # noqa: F811
    client, manager, source = failed_client
    before = client.get("/jobs").json()
    root = manager.order_path(source).parent
    files = _snapshot(root)
    response = client.get(f"/jobs/{source}/checkpoint-validation")
    assert response.status_code == 200
    assert response.json()["check_scope"] == "direct_node_checkpoint_files"
    assert client.get("/jobs").json() == before
    assert _snapshot(root) == files
    monkeypatch.setattr(manager._orders, "get", lambda _: None)
    report = client.get(f"/jobs/{source}/checkpoint-validation").json()
    assert report["issues"][0]["code"] == "CHECKPOINT_SOURCE_UNAVAILABLE"
    assert client.get("/jobs/not-found/checkpoint-validation").status_code == 404
    schema = client.get("/openapi.json").json()
    assert "get" in schema["paths"]["/jobs/{job_id}/checkpoint-validation"]
