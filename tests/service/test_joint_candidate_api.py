"""Public controlled Joint HTTP admission; authorized minimum CPU fixtures."""

import json

import numpy as np
import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.node_runner import FunctionNodeRunner, NodeRunnerRegistry
from dsnnml.service.runner import DefaultJobRunner
from tests.service.test_joint_candidate_admission import register
from tests.service.test_joint_candidate_assessment import real_parent
from tests.service.test_joint_candidate_execution import setup
from tests.service.test_joint_candidate_lifecycle import terminal
from tests.service.test_joint_parent import file_bytes
from tests.service.test_joint_snapshot import joint_case  # noqa: F401
from tests.service.test_joint_temporal import request, source, wait


@pytest.fixture
def case(tmp_path, joint_case):  # noqa: F811
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        manager = app.state.manager
        parent, recipe, ref = setup(manager.jobs_dir, joint_case[2])
        real_parent(parent, recipe, joint_case[1])
        order = json.loads(manager.order_path("parent").read_text(encoding="utf-8"))
        order["order_id"] = "parent-order"
        register(manager, "parent", order, "succeeded")
        body = dict(artifact=ref.to_dict(), reason="Joint HTTP candidate", epochs=2, batch_size=7, device="cpu",
            idempotency_key="candidate-one")
        yield client, manager, body


def test_http_parent_candidate_assessment_and_idempotency(tmp_path):
    artifact = source(tmp_path)
    app = create_app(jobs_dir=tmp_path / "jobs")
    with TestClient(app) as client:
        manager = app.state.manager
        submitted = client.post("/production-orders", json=request(artifact))
        assert submitted.status_code == 202, submitted.text
        parent_id = submitted.json()["job_id"]
        assert wait(client, parent_id)["status"] == "succeeded"
        parent_files = file_bytes(manager._job_dir(parent_id))
        with np.load(artifact.local_path()) as arrays:
            times, fields = arrays["times"], arrays["snapshots"] + np.float32(.2)
        path = tmp_path / "new.npz"
        np.savez(path, times=times, snapshots=fields)
        metadata = {**artifact.metadata, "contract_id": "same-grid-temporal-v1", "dataset_version": "new-v1",
            "point_ids": ["a", "b", "c"], "field_variables": ["pressure"]}
        new = ArtifactRef.from_local_file("new", path, kind="dataset", format="npz", metadata=metadata).to_dict()
        old = artifact.to_dict()
        old["kind"] = "dataset"
        old["metadata"] = {**metadata, "dataset_version": "old-v1"}
        body = dict(artifact=new, reason="HTTP full chain", epochs=2, batch_size=7, device="cpu",
            assessment={"retention_data": old, "adaptation_data": new}, idempotency_key="same")
        preview = client.post(f"/jobs/{parent_id}/candidates/validate", json=body).json()
        assert preview["eligible"] and preview["submission_status"] == "conditional", json.dumps(preview, ensure_ascii=False)
        assert preview["assessment_status"] == "files_validated"
        response = client.post(f"/jobs/{parent_id}/candidates", json=body)
        assert response.status_code == 202, response.text
        created = response.json()
        done = terminal(manager, created["job_id"])
        assert done["status"] == "succeeded", done.get("error")
        assert created["delivery_capability"]["downloadable_formats"] == ["onnx"]
        order = manager._orders.get_run_with_order(done["job_id"])["order"]
        assert order["delivery_options"] == {"onnx_simplify": False, "fmu_readiness_check": False}
        card = client.get(f'/jobs/{done["job_id"]}/card').json()
        assert card["evaluation"]["candidate_assessment"] == done["summary"]["candidate_assessment"]
        assert not card["evaluation"]["candidate_assessment"]["production_approved"]
        assert client.get(f'/jobs/{done["job_id"]}/model').status_code == 200
        assert client.get(f'/jobs/{done["job_id"]}/fmu').status_code == 404
        replay = client.post(f"/jobs/{parent_id}/candidates", json=body)
        assert replay.status_code == 202 and replay.json()["idempotent_replay"], replay.text
        assert replay.json()["job_id"] == done["job_id"]
        conflict = client.post(f"/jobs/{parent_id}/candidates", json={**body, "reason": "changed"})
        assert conflict.status_code == 409 and conflict.json()["error"]["code"] == "ORDER_CONFLICT"
        assert len(manager._orders.list_runs()) == 2 and file_bytes(manager._job_dir(parent_id)) == parent_files
        # Reusing the direct parent's observations is still not new training.
        rejected = client.post(f'/jobs/{done["job_id"]}/candidates', json=body)
        assert rejected.status_code == 409 and rejected.json()["error"]["code"] == "JOINT_CANDIDATE_PREFLIGHT_FAILED"
        raw = dict(recipe_snapshot=order["recipe_snapshot"], data_bindings=order["data_bindings"], name="bypass")
        assert client.post("/production-orders", json=raw).status_code == 422


@pytest.mark.parametrize("fault,code", [
    ("cuda", "COMPUTE_DEVICE_UNSUPPORTED"), ("inherit_cuda", "COMPUTE_DEVICE_UNSUPPORTED"),
    ("process", "JOINT_CANDIDATE_NOT_AVAILABLE"), ("custom", "JOINT_CANDIDATE_NOT_AVAILABLE"),
    ("order", "JOINT_CANDIDATE_ADMISSION_INVALID"), ("parent_failed", "JOINT_CANDIDATE_ADMISSION_INVALID"),
    ("checksum", "JOINT_CANDIDATE_PREFLIGHT_FAILED"), ("cnn", "CANDIDATE_CONFIGURATION_INVALID"),
])
def test_rejected_requests_do_not_reserve_or_enqueue(case, monkeypatch, fault, code):
    client, manager, body = case
    if fault == "cuda":
        body["device"] = "cuda:0"
    elif fault in {"inherit_cuda", "parent_failed"}:
        value = manager.get("parent")
        value["device" if fault == "inherit_cuda" else "status"] = "cuda:0" if fault == "inherit_cuda" else "failed"
        manager._persist(value)
        body.pop("device")
    elif fault == "process":
        monkeypatch.setattr(manager, "_execution_mode", "process")
    elif fault == "custom":
        monkeypatch.setattr(manager, "_runner", lambda ctx: {})
    elif fault == "order":
        manager.order_path("parent").write_text("{}", encoding="utf-8")
    elif fault == "checksum":
        body["artifact"]["checksum"] = "sha256:" + "0" * 64
    else:
        body["cnn_update_policy"] = {"mode": "all", "batch_norm_statistics": "freeze"}
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("GPU discovery"))
    monkeypatch.setattr(manager, "_enqueue_run", lambda *a, **k: pytest.fail("invalid request enqueued"))
    response = client.post("/jobs/parent/candidates", json=body)
    assert response.status_code in {409, 422} and response.json()["error"]["code"] == code, response.text
    assert str(manager.jobs_dir) not in response.text and len(manager._orders.list_runs()) == 1


def test_http_direct_retry_preview_replay_and_no_final_epoch_update(case, monkeypatch):
    import dsnnml.service.joint_candidate_execution as module

    client, manager, body = case
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("JointTemporalField", module.execute_joint_candidate))
    manager._runner = DefaultJobRunner(node_runners=registry)
    deliver = module._deliver

    def fail(*args, **kwargs):
        raise RuntimeError("controlled delivery failure")

    monkeypatch.setattr(module, "_deliver", fail)
    response = client.post("/jobs/parent/candidates", json=body)
    assert response.status_code == 202, response.text
    first = terminal(manager, response.json()["job_id"])
    assert first["status"] == "failed"
    assert client.get(f'/jobs/{first["job_id"]}/model').status_code == 409
    retry_body = {"idempotency_key": "retry-one", "reason": "deliver"}
    with monkeypatch.context() as patch:
        patch.setattr(torch, "load", lambda *a, **k: pytest.fail("retry preview loaded tensors"))
        preview = client.post(f'/jobs/{first["job_id"]}/retry/validate', json=retry_body)
    assert preview.status_code == 200 and preview.json()["eligible"], preview.text
    assert preview.json()["checkpoint_eligibility"] == "not_fully_evaluated"
    assert len(manager._orders.list_runs()) == 2
    monkeypatch.setattr(module, "_deliver", deliver)
    monkeypatch.setattr(torch.optim.Adam, "step", lambda *a, **k: pytest.fail("final epoch updated again"))
    response = client.post(f'/jobs/{first["job_id"]}/retry', json=retry_body)
    assert response.status_code == 202, response.text
    last = terminal(manager, response.json()["job_id"])
    assert last["status"] == "succeeded", last.get("error")
    assert last["summary"]["resumed_from_epoch"] == 2 and last["summary"]["resume_source_job_id"] == first["job_id"]
    assert last["order_id"] == first["order_id"] and last["attempt"] == 2
    for suffix in ("retry/validate", "retry"):
        replay = client.post(f'/jobs/{first["job_id"]}/{suffix}', json=retry_body)
        assert replay.status_code in {200, 202} and replay.json()["idempotent_replay"], replay.text
        conflict = client.post(f'/jobs/{first["job_id"]}/{suffix}', json={**retry_body, "reason": "different"})
        if suffix.endswith("validate"):
            assert not conflict.json()["eligible"] and conflict.json()["issues"][0]["code"] == "JOB_RETRY_CONFLICT"
        else:
            assert conflict.status_code == 409 and conflict.json()["error"]["code"] == "JOB_RETRY_CONFLICT"
    assert client.post(f'/jobs/{last["job_id"]}/retry', json={}).status_code == 409
    assert len(manager._orders.list_runs()) == 3


def test_no_epoch_failure_cannot_silently_restart(case, monkeypatch):
    client, manager, body = case

    def fail(*args, **kwargs):
        raise RuntimeError("controlled dispatch failure")

    monkeypatch.setattr(manager._pool, "submit", fail)
    response = client.post("/jobs/parent/candidates", json=body)
    assert response.status_code == 409 and response.json()["error"]["code"] == "JOINT_CANDIDATE_REQUEST_FAILED", response.text
    response = client.post("/jobs/parent/candidates", json=body)
    assert response.status_code == 202, response.text
    assert response.json()["idempotent_replay"]
    job = response.json()["job_id"]
    assert manager.get(job)["status"] == "failed"
    for suffix in ("retry/validate", "retry"):
        response = client.post(f"/jobs/{job}/{suffix}", json={})
        if suffix.endswith("validate"):
            assert not response.json()["eligible"]
            assert response.json()["issues"][0]["code"] == "JOINT_CANDIDATE_RETRY_INVALID"
        else:
            assert response.status_code == 409 and response.json()["error"]["code"] == "JOINT_CANDIDATE_RETRY_INVALID"
    assert len(manager._orders.list_runs()) == 2


def test_concurrent_http_replay_and_queued_cancel(case, monkeypatch):
    from concurrent.futures import Future, ThreadPoolExecutor

    client, manager, body = case
    dispatched = []

    def queued(*args, **kwargs):
        dispatched.append(args)
        return Future()

    monkeypatch.setattr(manager._pool, "submit", queued)
    with ThreadPoolExecutor(max_workers=2) as pool:
        results = list(pool.map(lambda _: client.post("/jobs/parent/candidates", json=body), range(2)))
    assert all(response.status_code == 202 for response in results), [response.text for response in results]
    assert len(dispatched) == 1
    assert sorted(response.json()["idempotent_replay"] for response in results) == [False, True]
    job = results[0].json()["job_id"]
    canceled = client.post(f"/jobs/{job}/cancel", json={})
    assert canceled.status_code == 200 and manager.get(job)["status"] == "canceled", canceled.text
    replay = client.post("/jobs/parent/candidates", json=body)
    assert replay.json()["job_id"] == job and replay.json()["status"] == "canceled"
    assert replay.json()["idempotent_replay"] and len(dispatched) == 1
    assert client.post(f"/jobs/{job}/retry", json={}).status_code == 409


@pytest.mark.parametrize("key,value", [("delivery_options", {"onnx_simplify": True}),
    ("runtime", {"internal_execution_contract": "joint-candidate-lifecycle-v1"}), ("epochs", 257)])
def test_http_cannot_supply_internal_runtime_or_delivery_overrides(case, monkeypatch, key, value):
    client, manager, body = case
    monkeypatch.setattr(manager, "_enqueue_run", lambda *a, **k: pytest.fail("malformed body enqueued"))
    response = client.post("/jobs/parent/candidates", json={**body, key: value})
    assert response.status_code == 422 and len(manager._orders.list_runs()) == 1


def test_http_default_spawn_retry_after_terminal_failure(case, monkeypatch):
    client, manager, body = case
    acceptance = manager._apply_acceptance

    def fail(**kwargs):
        raise RuntimeError("controlled post-worker failure")

    monkeypatch.setattr(manager, "_apply_acceptance", fail)
    response = client.post("/jobs/parent/candidates", json=body)
    assert response.status_code == 202, response.text
    first = terminal(manager, response.json()["job_id"])
    assert first["status"] == "failed" and "post-worker" in first["error"]
    assert client.get(f'/jobs/{first["job_id"]}/model').status_code == 409
    monkeypatch.setattr(manager, "_apply_acceptance", acceptance)
    response = client.post(f'/jobs/{first["job_id"]}/retry', json={"idempotency_key": "spawn-retry"})
    assert response.status_code == 202, response.text
    last = terminal(manager, response.json()["job_id"])
    assert last["status"] == "succeeded", last.get("error")
    assert last["summary"]["resumed_from_epoch"] == 2
    stages = client.get(f'/jobs/{last["job_id"]}/stages').json()
    assert stages[0]["execution_runtime"]["executor"] == "node_process"
    assert not stages[0]["cache_reusable"]
