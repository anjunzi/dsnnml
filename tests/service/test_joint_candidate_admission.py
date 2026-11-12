"""Authority and file-only guards, using non-numerical owned file fixtures."""

import hashlib
import json
from copy import deepcopy

import onnx  # noqa: F401 -- preserve Windows native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.candidate_parent import CandidateParentError, candidate_parent_report
from dsnnml.service.checkpoint_integrity import checkpoint_identity
from dsnnml.service.joint_candidate_admission import joint_parent_authority_guard
from dsnnml.service.schemas import IncrementalCandidateSubmit
from tests.service.test_joint_candidate_runtime import fingerprint, order_for
from tests.service.test_joint_parent import file_bytes, fixture_files
from tests.service.test_temporal_candidate_data import source


def register(manager, job_id, order, status):
    root = manager.jobs_dir / job_id
    root.mkdir(exist_ok=True)
    run = {"job_id": job_id, "order_id": order["order_id"], "status": status,
        "device": "cpu", "delivery_options": order.get("delivery_options", {})}
    manager._orders.reserve(order=order, job_id=job_id, request_fingerprint=order["order_id"], idempotency_key=None)
    manager._orders.upsert_run(run)
    (root / "order.json").write_text(json.dumps(order), encoding="utf-8")
    (root / "status.json").write_text(json.dumps(run), encoding="utf-8")
    return run


@pytest.fixture
def case(tmp_path):
    def forbidden(*args, **kwargs):
        pytest.fail("read-only admission must not enqueue or train")

    app = create_app(jobs_dir=tmp_path / "jobs", runner=forbidden)
    with TestClient(app) as client:
        manager = app.state.manager
        # These files test ownership and hashes only, not tensor eligibility.
        parent, _, _, recipe = fixture_files(manager.jobs_dir,
            {"source_identity": "c" * 64, "basis_identity": "d" * 64})
        original = json.loads((parent / "order.json").read_text(encoding="utf-8"))
        original["order_id"] = "parent-order"
        parent_run = register(manager, "parent", original, "succeeded")
        folder = tmp_path / "data"
        folder.mkdir()
        ref, _ = source(folder)
        order = order_for(recipe, ref)
        run = register(manager, "candidate", order, "failed")
        progress = manager.jobs_dir / "candidate/checkpoints/in_progress"
        progress.mkdir(parents=True)
        stem, identity = checkpoint_identity("JointTemporalField", "joint", fingerprint(order))
        path = progress / (stem + "-" + "a" * 32 + ".pt")
        path.write_bytes(b"file-only progress: not a torch snapshot or optimizer")
        manifest = {**identity, "completed_epoch": 2, "checkpoint_file": path.name,
            "sha256": hashlib.sha256(path.read_bytes()).hexdigest(), "size_bytes": path.stat().st_size}
        pointer = progress / (stem + "-resume.json")
        pointer.write_text(json.dumps(manifest), encoding="utf-8")
        yield client, manager, parent_run, run, order, path, pointer, manifest


def test_joined_authority_is_detached_and_never_falls_back_to_files(case):
    _, manager, parent, _, _, _, _, _ = case
    value = manager._orders.get_run_with_order("parent")
    assert value["run"] == parent and value["order"]["order_id"] == "parent-order"
    value["run"]["status"] = "failed"
    assert manager._orders.get_run_with_order("parent")["run"]["status"] == "succeeded"
    with manager._orders._connect() as connection:
        connection.execute("DELETE FROM production_orders WHERE order_id = ?", ("parent-order",))
    assert manager.order_path("parent").exists()
    assert manager._orders.get_run_with_order("parent")["order"] is None
    assert manager._orders.get_run_with_order("unknown") is None


def test_file_inspection_is_readonly_and_does_not_claim_numerical_recovery(case, monkeypatch):
    _, manager, _, _, order, _, _, _ = case
    before = {name: file_bytes(manager.jobs_dir / name) for name in ("parent", "candidate")}
    runs, orders = manager._orders.list_runs(), manager._orders.list()
    monkeypatch.setattr(torch, "load", lambda *a, **k: pytest.fail("file-only gate loaded tensors"))
    monkeypatch.setattr(torch.optim.Adam, "__init__", lambda *a, **k: pytest.fail("optimizer construction"))
    monkeypatch.setattr(manager, "_enqueue_run", lambda *a, **k: pytest.fail("unexpected enqueue"))
    result = manager._inspect_joint_candidate_retry("candidate")
    assert result["submission_status"] == "not_available"
    assert result["checkpoint_status"] == "files_verified"
    assert result["checkpoint_eligibility"] == "not_fully_evaluated"
    assert result["order_id"] == order["order_id"] and result["completed_epoch"] == 2
    assert result["execution_fingerprint"] == fingerprint(order)
    assert before == {name: file_bytes(manager.jobs_dir / name) for name in before}
    assert runs == manager._orders.list_runs() and orders == manager._orders.list()


@pytest.mark.parametrize("fault", ["source_state", "source_disk_state", "source_order", "source_order_missing",
    "source_device", "parent_state", "parent_disk_state", "parent_order", "parent_order_missing", "parent_artifact",
    "checkpoint_missing", "checkpoint_corrupt", "fingerprint", "epoch_zero", "epoch_bool", "epoch_over", "batch"])
def test_retry_file_gate_rejects_inconsistent_authority_or_progress(case, fault):
    _, manager, parent, run, order, path, pointer, manifest = case
    if fault in {"source_state", "source_device", "parent_state"}:
        value = deepcopy(parent if fault == "parent_state" else run)
        value["device" if fault == "source_device" else "status"] = "cuda:0" if fault == "source_device" else "running"
        manager._orders.upsert_run(value)
    elif fault in {"source_disk_state", "parent_disk_state"}:
        name = "parent" if fault == "parent_disk_state" else "candidate"
        (manager.jobs_dir / name / "status.json").write_text("{}", encoding="utf-8")
    elif fault in {"source_order", "parent_order"}:
        name = "parent" if fault == "parent_order" else "candidate"
        manager.order_path(name).write_text("{}", encoding="utf-8")
    elif fault in {"source_order_missing", "parent_order_missing"}:
        oid = "parent-order" if fault == "parent_order_missing" else order["order_id"]
        with manager._orders._connect() as connection:
            connection.execute("DELETE FROM production_orders WHERE order_id = ?", (oid,))
    elif fault == "parent_artifact":
        (manager.jobs_dir / "parent/joint/joint.pt").write_bytes(b"damaged parent")
    elif fault == "checkpoint_missing":
        path.unlink()
    elif fault == "checkpoint_corrupt":
        path.write_bytes(b"damaged progress")
    else:
        if fault == "fingerprint":
            manifest["execution_fingerprint"] = "f" * 64
        elif fault == "batch":
            manifest["completed_batches"] = 0
        else:
            manifest["completed_epoch"] = {"epoch_zero": 0, "epoch_bool": True, "epoch_over": 257}[fault]
        pointer.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(CandidateParentError) as failure:
        manager._inspect_joint_candidate_retry("candidate")
    assert failure.value.code == "JOINT_CANDIDATE_RETRY_INVALID"
    assert str(manager.jobs_dir) not in failure.value.message_zh
    assert len(manager.list()) == 2


@pytest.mark.parametrize("phase", ["before", "after"])
def test_parent_guard_http_rejects_disk_order_divergence(case, monkeypatch, phase):
    client, manager, _, _, _, _, _, _ = case
    if phase == "after":
        import dsnnml.service.candidate_parent as module

        original = module.inspect_candidate_parent

        def changed(*args, **kwargs):
            result = original(*args, **kwargs)
            manager.order_path("parent").write_text("{}", encoding="utf-8")
            return result

        monkeypatch.setattr(module, "inspect_candidate_parent", changed)
    else:
        manager.order_path("parent").write_text("{}", encoding="utf-8")
    response = client.get("/jobs/parent/candidate-parent-validation")
    assert response.status_code == 200
    report = response.json()
    assert not report["eligible"] and report["submission_status"] == "not_available"
    assert report["issues"][0]["code"] == "JOINT_PARENT_AUTHORITY_INVALID"
    assert report["observed_hashes"] == {}


def test_valid_parent_http_remains_readonly_not_available(case):
    client, manager, _, _, _, _, _, _ = case
    before = file_bytes(manager.jobs_dir / "parent")
    report = client.get("/jobs/parent/candidate-parent-validation").json()
    assert report["eligible"] and report["submission_status"] == "not_available"
    assert before == file_bytes(manager.jobs_dir / "parent")


@pytest.mark.parametrize("phase", ["before", "after"])
def test_numerical_preview_uses_authority_before_and_after_child(case, monkeypatch, phase):
    import dsnnml.service.candidate_validation as module

    client, manager, parent, _, order, _, _, _ = case
    called = []

    def child(command, **kwargs):
        from pathlib import Path
        from types import SimpleNamespace

        called.append(True)
        report = module._report("parent")
        report.update(eligible=True, submission_status="not_available")
        Path(command[-1]).write_text(json.dumps(report), encoding="utf-8")
        manager._orders.upsert_run({**parent, "status": "failed"})
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", child)
    if phase == "before":
        manager.order_path("parent").write_text("{}", encoding="utf-8")
    body = IncrementalCandidateSubmit(artifact=order["data_bindings"]["joint.training_data"], reason="authority preview").model_dump()
    result = client.post("/jobs/parent/candidates/validate", json=body)
    assert result.status_code == 200, result.text
    report = result.json()
    assert not report["eligible"] and report["submission_status"] == "not_available"
    assert report["issues"][0]["code"] == "JOINT_PARENT_AUTHORITY_INVALID"
    assert len(called) == (phase == "after")


def test_joint_file_cannot_disguise_a_different_authoritative_model(case):
    _, manager, parent, _, _, _, _, _ = case
    with manager._orders._connect() as connection:
        value = manager._orders.get("parent-order")["order"]
        value["recipe_snapshot"]["nodes"][0]["component"] = "CNNFieldEncoder"
        connection.execute("UPDATE production_orders SET order_json = ? WHERE order_id = ?",
            (json.dumps(value), "parent-order"))
    guard = joint_parent_authority_guard(manager._orders, manager.jobs_dir, parent)
    result = candidate_parent_report(parent, manager.order_path("parent"), manager.model_path("parent"), authority_check=guard)
    assert not result["eligible"] and result["issues"][0]["code"] == "JOINT_PARENT_AUTHORITY_INVALID"


def test_changed_authority_during_checkpoint_scan_is_rejected(case, monkeypatch):
    import dsnnml.service.joint_candidate_admission as module

    _, manager, _, run, _, _, _, _ = case
    original = module.inspect_checkpoint

    def change(*args, **kwargs):
        result = original(*args, **kwargs)
        manager._orders.upsert_run({**run, "status": "running"})
        return result

    monkeypatch.setattr(module, "inspect_checkpoint", change)
    with pytest.raises(CandidateParentError) as failure:
        manager._inspect_joint_candidate_retry("candidate")
    assert failure.value.code == "JOINT_CANDIDATE_RETRY_INVALID"


def test_parent_artifact_changed_during_checkpoint_scan_is_rejected(case, monkeypatch):
    import dsnnml.service.joint_candidate_admission as module

    _, manager, _, _, _, _, _, _ = case
    original = module.inspect_checkpoint

    def change(*args, **kwargs):
        result = original(*args, **kwargs)
        (manager.jobs_dir / "parent/joint/joint.pt").write_bytes(b"changed during checkpoint scan")
        return result

    monkeypatch.setattr(module, "inspect_checkpoint", change)
    with pytest.raises(CandidateParentError) as failure:
        manager._inspect_joint_candidate_retry("candidate")
    assert failure.value.code == "JOINT_CANDIDATE_RETRY_INVALID"


def test_public_retry_cannot_enqueue_internal_candidate_even_with_files(case, monkeypatch):
    client, manager, _, _, _, _, _, _ = case
    assert manager._inspect_joint_candidate_retry("candidate")["checkpoint_status"] == "files_verified"
    monkeypatch.setattr(manager, "_enqueue_run", lambda *a, **k: pytest.fail("closed candidate was enqueued"))
    before = manager._orders.list_runs()
    preview = client.post("/jobs/candidate/retry/validate", json={"idempotency_key": "not-consumed"}).json()
    actual = client.post("/jobs/candidate/retry", json={"idempotency_key": "not-consumed"})
    assert not preview["eligible"] and preview["checkpoint_eligibility"] == "not_evaluated"
    assert actual.status_code == 409
    assert preview["issues"][0]["code"] == actual.json()["error"]["code"] == "JOINT_CANDIDATE_NOT_AVAILABLE"
    assert before == manager._orders.list_runs()
