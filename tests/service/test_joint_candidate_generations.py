"""Owned Joint generations: direct weights, flat fit origin and fail-closed reads."""

import json
from copy import deepcopy
from pathlib import Path

import numpy as np
import onnx  # noqa: F401 -- Windows native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.candidate_parent import candidate_recipe
from dsnnml.service.joint_parent import read_joint_parent
from dsnnml.service.parent_snapshot import _stage_snapshot_location, decode_snapshot_bytes
from dsnnml.service.temporal_candidate_data import open_temporal_candidate_data
from dsnnml.training.joint_candidate import fit_joint_candidate
from dsnnml.training.joint_temporal import data_parameters
from tests.service.test_joint_candidate_admission import register
from tests.service.test_joint_candidate_assessment import real_parent
from tests.service.test_joint_candidate_execution import setup
from tests.service.test_joint_candidate_lifecycle import terminal
from tests.service.test_joint_parent import file_bytes
from tests.service.test_joint_snapshot import joint_case  # noqa: F401


@pytest.fixture(scope="module")
def generations(tmp_path_factory, joint_case):  # noqa: F811
    root = tmp_path_factory.mktemp("joint-generations")
    app = create_app(jobs_dir=root / "jobs")
    with TestClient(app) as client:
        manager = app.state.manager
        parent, recipe, ref = setup(manager.jobs_dir, joint_case[2])
        real_parent(parent, recipe, joint_case[1])
        order = json.loads(manager.order_path("parent").read_text(encoding="utf-8"))
        order["order_id"] = "parent-order"
        register(manager, "parent", order, "succeeded")
        body = dict(artifact=ref.to_dict(), reason="first generation", epochs=2, batch_size=7,
            seed=42, lr=.001, device="cpu", idempotency_key="generation-one")
        before = file_bytes(parent)
        response = client.post("/jobs/parent/candidates", json=body)
        assert response.status_code == 202, response.text
        first = terminal(manager, response.json()["job_id"])
        assert first["status"] == "succeeded", first.get("error")
        assert before == file_bytes(parent)
        with np.load(ref.local_path()) as arrays:
            path = root / "second.npz"
            np.savez(path, times=arrays["times"], snapshots=arrays["snapshots"] + np.float32(.3))
        new = ArtifactRef.from_local_file("generation-two", path, kind="dataset", format="npz",
            metadata={**ref.metadata, "dataset_version": "generation-two-v1"})
        body.update(artifact=new.to_dict(), reason="second generation", idempotency_key="generation-two")
        yield client, manager, first, body, ref


def payload(manager, job):
    location = _stage_snapshot_location(manager._job_dir(job), "JointTemporalField", "checkpoint")
    return decode_snapshot_bytes(location[0].read_bytes())


def test_two_generations_direct_weights_root_origin_assessment_and_retry(generations, monkeypatch):
    client, manager, first, body, first_data = generations
    job = first["job_id"]
    body = deepcopy(body)
    body["assessment"] = {"retention_data": first_data.to_dict(), "adaptation_data": body["artifact"]}
    first_files = file_bytes(manager._job_dir(job))
    # Completed direct parent is self-contained: do not traverse its ancestor.
    ancestor = manager._job_dir("parent")
    held = ancestor.with_name("held-ancestor")
    ancestor.rename(held)
    try:
        preview = client.post(f"/jobs/{job}/candidates/validate", json=body).json()
        assert preview["eligible"] and preview["submission_status"] == "conditional", json.dumps(preview, ensure_ascii=False)
        assert "service_candidate_generations" not in preview["pending_checks"]
        order = manager._orders.get_run_with_order(job)["order"]
        hashes = {key: preview["observed_hashes"][key] for key in ("checkpoint_sha256", "model_sha256")}
        recipe = candidate_recipe(order, job, hashes, body)
        prepared = read_joint_parent(manager.jobs_dir / "comparison", recipe)
        with open_temporal_candidate_data(body["artifact"], data_parameters(recipe["nodes"][0]["parameters"])) as (_, data, _):
            expected = fit_joint_candidate(prepared.fit, prepared.evidence, data, **prepared.budget,
                device="cpu", candidate_id="numeric-reference")
        apply = manager._apply_acceptance

        def fail(*args, **kwargs):
            raise RuntimeError("controlled second-generation terminal failure")

        monkeypatch.setattr(manager, "_apply_acceptance", fail)
        response = client.post(f"/jobs/{job}/candidates", json=body)
        assert response.status_code == 202, response.text
        failed = terminal(manager, response.json()["job_id"])
        assert failed["status"] == "failed"
        monkeypatch.setattr(manager, "_apply_acceptance", apply)
        retry = client.post(f'/jobs/{failed["job_id"]}/retry/validate', json={})
        assert retry.status_code == 200 and retry.json()["eligible"], retry.text
        response = client.post(f'/jobs/{failed["job_id"]}/retry', json={"reason": "finish second generation"})
        assert response.status_code == 202, response.text
        second = terminal(manager, response.json()["job_id"])
        assert second["status"] == "succeeded", second.get("error")
        assert second["summary"]["resumed_from_epoch"] == 2
        actual = payload(manager, second["job_id"])
        for key, value in expected.model.state_dict().items():
            assert torch.equal(value.cpu(), actual["state_dict"][key]), key
        assert actual["history"] == expected.history
        origin = actual["training_evidence"]["frozen_parent"]
        previous = payload(manager, job)["training_evidence"]["frozen_parent"]
        assert origin["parent_identity"] == prepared.identity
        assert all(origin[key] == previous[key] for key in ("pod_source_identity", "normalization_source_identity", "pod_fit_samples"))
        assert actual["training_evidence"]["source_identity"] != prepared.fit.source_identity
        assert not any("optimizer" in key for key in actual)
        assessment = second["summary"]["candidate_assessment"]
        assert assessment["parent_job_id"] == job
        assert assessment["parent_model_sha256"] == hashes["model_sha256"]
        assert assessment["parent_identity"] == prepared.identity
        assert not assessment["production_approved"]
        assert client.get(f'/jobs/{second["job_id"]}/candidate-parent-validation').json()["eligible"]
        # A successful retry can itself parent the next generation. Reusing an
        # earlier ancestor's data is not rejected as direct-parent duplication;
        # global provenance/repetition is an external review, not this check.
        count = len(manager._orders.list_runs())
        third = {**body, "artifact": first_data.to_dict(), "idempotency_key": "preview-only-third"}
        third.pop("assessment")
        report = client.post(f'/jobs/{second["job_id"]}/candidates/validate', json=third).json()
        assert report["eligible"] and report["submission_status"] == "conditional", report
        assert len(manager._orders.list_runs()) == count
        assert file_bytes(manager._job_dir(job)) == first_files
    finally:
        held.rename(ancestor)


@pytest.mark.parametrize("fault", ["marker", "disk_marker", "failed", "canceled", "stage_fp",
    "candidate_id", "lineage_parent", "lineage_hash", "lineage_identity", "lineage_data", "lineage_publish"])
def test_candidate_parent_authority_and_lineage_rejections(generations, monkeypatch, fault):
    client, manager, first, body, _ = generations
    job = first["job_id"]
    directory = manager._job_dir(job)
    status_path = directory / "status.json"
    stage_path = next((directory / "stages").glob("*.json"))
    status_bytes, stage_bytes = status_path.read_bytes(), stage_path.read_bytes()
    original = deepcopy(manager.get(job))
    count = len(manager._orders.list_runs())
    try:
        if fault in {"marker", "failed", "canceled"}:
            changed = deepcopy(original)
            if fault == "marker":
                changed.pop("internal_execution_contract")
            else:
                changed["status"] = fault
            manager._persist(changed)
        elif fault == "disk_marker":
            changed = json.loads(status_bytes)
            changed.pop("internal_execution_contract")
            status_path.write_text(json.dumps(changed), encoding="utf-8")
        else:
            stage = json.loads(stage_bytes)
            metadata = stage["output_artifacts"]["predictions"]["metadata"]
            if fault == "stage_fp":
                stage["execution_fingerprint"] = "e" * 64
            elif fault == "candidate_id":
                metadata["candidate_id"] = "foreign-order"
            else:
                key, value = {"lineage_parent": ("parent_job_id", "foreign-parent"),
                    "lineage_hash": ("checkpoint_sha256", "e" * 64),
                    "lineage_identity": ("parent_identity", "e" * 64),
                    "lineage_data": ("candidate_dataset_fingerprint", {}),
                    "lineage_publish": ("auto_publish", True)}[fault]
                metadata["incremental"][key] = value
            stage_path.write_text(json.dumps(stage), encoding="utf-8")
        monkeypatch.setattr(manager, "_enqueue_run", lambda *a, **k: pytest.fail("invalid parent enqueued"))
        response = client.post(f"/jobs/{job}/candidates", json=body)
        assert response.status_code in {409, 422}, response.text
        if fault.startswith("lineage_") or fault == "candidate_id":
            assert response.json()["error"]["code"] == "JOINT_CANDIDATE_PREFLIGHT_FAILED"
        assert str(Path(manager.jobs_dir)) not in response.text
        assert len(manager._orders.list_runs()) == count
    finally:
        manager._persist(original)
        status_path.write_bytes(status_bytes)
        stage_path.write_bytes(stage_bytes)
