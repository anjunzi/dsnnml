"""Read-only Joint preview; file eligibility never opens candidate submission."""

import hashlib
import json
import subprocess

import numpy as np
import onnx  # noqa: F401 -- preserve Windows native import order
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.service.app import create_app
from dsnnml.service.candidate_parent import (
    CandidateParentError,
    candidate_parent_report,
    inspect_candidate_parent,
)
from dsnnml.service.candidate_validation import _validate, candidate_validation_report
from dsnnml.service.schemas import (
    CandidateParentValidation,
    CandidateValidation,
    IncrementalCandidateSubmit,
)
from tests.service.test_joint_candidate_execution import setup
from tests.service.test_joint_parent import file_bytes
from tests.service.test_joint_snapshot import joint_case  # noqa: F401
from tests.service.test_joint_temporal import request as order_request
from tests.service.test_joint_temporal import source, wait


def inputs(tmp_path, payload):
    parent, recipe, ref = setup(tmp_path, payload)
    body = IncrementalCandidateSubmit(artifact=ref.to_dict(), reason="只读候选预检",
        epochs=2, batch_size=7, lr=.002, seed=9, device="cpu").model_dump()
    request = {"parent": {"job_id": "parent", "status": "succeeded", "device": "cpu"},
        "order_path": str(parent / "order.json"), "model_path": str(parent / "onnx/blackbox_step.onnx"), "body": body}
    return parent, recipe, request


def test_joint_preview_passes_without_training_writes_or_rng_changes(tmp_path, joint_case, monkeypatch):  # noqa: F811
    parent, _, request = inputs(tmp_path, joint_case[2])
    before, rng = file_bytes(tmp_path), torch.get_rng_state().clone()

    def forbidden(*args, **kwargs):
        pytest.fail("read-only preview executed a model or training")

    monkeypatch.setattr(torch.optim.Adam, "__init__", forbidden)
    monkeypatch.setattr(torch.nn.LSTM, "forward", forbidden)
    monkeypatch.setattr(type(joint_case[1].model.pod), "fit", forbidden)
    monkeypatch.setattr(torch.onnx, "export", forbidden)
    report = CandidateValidation(**_validate(request, tmp_path)).model_dump()
    assert report["eligible"] and not report["issues"]
    assert report["submission_status"] == "not_available" and report["resolved_device"] == "cpu"
    assert report["assessment_status"] == "not_requested" and report["assessment_files"] == {}
    assert {"physical_field_normalization", "frozen_parent_recipe", "new_dataset_identity"} <= set(report["checked"])
    assert "joint_candidate_order_admission" in report["pending_checks"]
    assert len(report["observed_hashes"]["training_fields_sha256"]) == 64
    assert file_bytes(tmp_path) == before and torch.equal(rng, torch.get_rng_state())
    prerequisites = CandidateParentValidation(**candidate_parent_report(request["parent"], parent / "order.json",
        parent / "onnx/blackbox_step.onnx")).model_dump()
    assert prerequisites["eligible"] and prerequisites["submission_status"] == "not_available"
    # The submission-side shared function retains its closed default gate.
    with pytest.raises(CandidateParentError) as failure:
        inspect_candidate_parent(request["parent"], parent / "order.json", parent / "onnx/blackbox_step.onnx")
    assert failure.value.code == "CANDIDATE_PARENT_UNSUPPORTED"


@pytest.mark.parametrize("fault,code", [
    ("authority_failed", "PARENT_NOT_SUCCEEDED"), ("saved_failed", "CANDIDATE_SNAPSHOT_INVALID"),
    ("same_data", "CANDIDATE_DATASET_INCOMPATIBLE"), ("test_only", "CANDIDATE_DATASET_INCOMPATIBLE"),
    ("interval", "CANDIDATE_DATASET_INCOMPATIBLE"), ("missing_version", "CANDIDATE_DATASET_INVALID"),
    ("axes", "CANDIDATE_DATASET_INVALID"), ("checksum", "CANDIDATE_DATASET_INVALID"),
    ("native_bytes", "PARENT_ARTIFACT_INVALID"), ("native_state", "CANDIDATE_SNAPSHOT_INVALID"),
    ("stage_size", "PARENT_ARTIFACT_INVALID"), ("stage_run", "PARENT_ARTIFACT_INVALID"),
    ("candidate_parent", "CANDIDATE_PARENT_UNSUPPORTED"), ("budget", "CANDIDATE_CONFIGURATION_INVALID"),
    ("assessment", "CANDIDATE_CONFIGURATION_INVALID"), ("cnn_policy", "CANDIDATE_CONFIGURATION_INVALID"),
])
def test_joint_preview_rejects_invalid_inputs_without_paths(tmp_path, joint_case, fault, code):  # noqa: F811
    parent, recipe, request = inputs(tmp_path, joint_case[2])
    body = request["body"]
    from dsnnml.domain.artifacts import ArtifactRef

    ref = ArtifactRef.from_value(body["artifact"])
    if fault == "authority_failed":
        request["parent"]["status"] = "failed"
    elif fault == "saved_failed":
        (parent / "status.json").write_text(json.dumps({"job_id": "parent", "status": "failed"}), encoding="utf-8")
    elif fault in {"same_data", "test_only", "interval"}:
        path = ref.local_path()
        with np.load(path) as archive:
            times, fields = archive["times"], archive["snapshots"]
        if fault == "interval":
            times = times * 2
        else:
            # Original actual observations, without subtract/rounding artifacts.
            fields = np.array(joint_case[0].flat_fields, copy=True).reshape(fields.shape)
            if fault == "test_only":
                fields[-1] += np.float32(.5)
        np.savez(path, times=times, snapshots=fields)
        body["artifact"]["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    elif fault == "missing_version":
        del body["artifact"]["metadata"]["dataset_version"]
    elif fault == "axes":
        body["artifact"]["metadata"]["point_ids"] = ["c", "b", "a"]
    elif fault == "checksum":
        body["artifact"]["checksum"] = "sha256:" + "0" * 64
    elif fault == "native_bytes":
        (parent / "joint/joint.pt").write_bytes(b"damaged")
    elif fault in {"stage_size", "stage_run", "native_state"}:
        stage_path, = (parent / "stages").glob("*.json")
        stage = json.loads(stage_path.read_text(encoding="utf-8"))
        if fault == "stage_size":
            stage["artifact_integrity"]["model"]["size_bytes"] += 1
        elif fault == "stage_run":
            stage["execution_runtime"]["run_id"] = "other"
        else:
            path = parent / "joint/joint.pt"
            payload = torch.load(path, map_location="cpu", weights_only=True)
            payload["state_dict"]["field_scale"].fill_(float("nan"))
            torch.save(payload, path)
            stage["artifact_integrity"]["checkpoint"].update(size_bytes=path.stat().st_size,
                sha256=hashlib.sha256(path.read_bytes()).hexdigest())
        stage_path.write_text(json.dumps(stage), encoding="utf-8")
    elif fault == "candidate_parent":
        (parent / "order.json").write_text(json.dumps({"recipe_snapshot": recipe}), encoding="utf-8")
    elif fault == "budget":
        body["epochs"] = 257
    elif fault == "assessment":
        body["assessment"] = {"retention_data": ref.to_dict()}  # Both fixed roles are required.
    else:
        body["cnn_update_policy"] = {"mode": "all", "batch_norm_stats": "freeze"}
    before = file_bytes(tmp_path)
    report = _validate(request, tmp_path)
    assert not report["eligible"] and report["issues"][0]["code"] == code, report
    assert str(tmp_path) not in json.dumps(report)
    assert file_bytes(tmp_path) == before


@pytest.mark.parametrize("requested,parent_device", [("cuda", "cpu"), ("gpu", "cpu"), (None, "cuda:0"), ("cpu", "cuda:0")])
def test_preview_cpu_selection_never_probes_cuda(tmp_path, joint_case, monkeypatch, requested, parent_device):  # noqa: F811
    _, _, request = inputs(tmp_path, joint_case[2])
    request["body"]["device"], request["parent"]["device"] = requested, parent_device
    monkeypatch.setattr(torch.cuda, "is_available", lambda: pytest.fail("CUDA discovery"))
    report = _validate(request, tmp_path)
    assert report["eligible"] == (requested == "cpu"), report
    assert report["submission_status"] == "not_available"
    if requested != "cpu":
        assert report["issues"][0]["code"] == "COMPUTE_DEVICE_UNSUPPORTED"


def test_real_timed_subprocess_preview(tmp_path, joint_case):  # noqa: F811
    parent, _, request = inputs(tmp_path, joint_case[2])
    before = file_bytes(tmp_path)
    report = candidate_validation_report(request["parent"], parent / "order.json", parent / "onnx/blackbox_step.onnx", request["body"])
    assert report["eligible"] and report["submission_status"] == "not_available", report
    assert file_bytes(tmp_path) == before


@pytest.mark.parametrize("target,code", [("data", "CANDIDATE_DATASET_INVALID"), ("parent", "CANDIDATE_SNAPSHOT_INVALID")])
def test_changes_during_preview_reject_before_success(tmp_path, joint_case, monkeypatch, target, code):  # noqa: F811
    import dsnnml.training.joint_candidate_identity as identity
    from dsnnml.domain.artifacts import ArtifactRef

    parent, _, request = inputs(tmp_path, joint_case[2])
    original = identity.validate_joint_candidate_data
    data_path = ArtifactRef.from_value(request["body"]["artifact"]).local_path()

    def changed(*args, **kwargs):
        result = original(*args, **kwargs)
        if target == "data":
            data_path.write_bytes(data_path.read_bytes() + b"changed during preview")
        else:
            (parent / "status.json").write_text(json.dumps({"job_id": "parent", "status": "failed"}), encoding="utf-8")
        return result

    monkeypatch.setattr(identity, "validate_joint_candidate_data", changed)
    report = _validate(request, tmp_path)
    assert not report["eligible"] and report["issues"][0]["code"] == code, report
    assert report["submission_status"] == "not_available"
    assert not list(tmp_path.glob("preview-*"))


@pytest.mark.parametrize("failure,code", [("timeout", "CANDIDATE_VALIDATION_TIMEOUT"), ("busy", "CANDIDATE_VALIDATION_BUSY")])
def test_preview_supervision_fails_closed(tmp_path, joint_case, monkeypatch, failure, code):  # noqa: F811
    import dsnnml.service.candidate_validation as module

    parent, _, request = inputs(tmp_path, joint_case[2])
    if failure == "timeout":
        def timed_out(*args, **kwargs):
            raise subprocess.TimeoutExpired("bounded preview", 45)
        monkeypatch.setattr(module.subprocess, "run", timed_out)
    else:
        assert module._SLOT.acquire(blocking=False)
    try:
        report = candidate_validation_report(request["parent"], parent / "order.json", parent / "onnx/blackbox_step.onnx", request["body"])
        assert not report["eligible"] and report["issues"][0]["code"] == code
    finally:
        if failure == "busy":
            module._SLOT.release()


def test_http_preview_of_real_parent_does_not_admit_candidate(tmp_path):
    artifact = source(tmp_path)
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        created = client.post("/production-orders", json=order_request(artifact))
        assert created.status_code == 202, created.text
        job = created.json()["job_id"]
        assert wait(client, job)["status"] == "succeeded"
        with np.load(artifact.local_path()) as archive:
            times, fields = archive["times"], archive["snapshots"] + np.float32(.2)
        candidate = tmp_path / "new.npz"
        np.savez(candidate, times=times, snapshots=fields)
        from dsnnml.domain.artifacts import ArtifactRef

        ref = ArtifactRef.from_local_file("candidate", candidate, format="npz", kind="dataset", metadata={
            "contract_id": "same-grid-temporal-v1", "dataset_version": "v2", "point_ids": ["a", "b", "c"], "field_variables": ["pressure"]})
        body = IncrementalCandidateSubmit(artifact=ref.to_dict(), reason="HTTP preview", epochs=2, device="cpu").model_dump()
        body["assessment"] = {role: ref.to_dict() for role in ("retention_data", "adaptation_data")}
        before = file_bytes(tmp_path / "jobs" / job)
        prerequisite = client.get(f"/jobs/{job}/candidate-parent-validation").json()
        assert prerequisite["eligible"] and prerequisite["submission_status"] == "conditional"
        report = client.post(f"/jobs/{job}/candidates/validate", json=body)
        assert report.status_code == 200, report.text
        assert report.json()["eligible"] and report.json()["submission_status"] == "conditional", report.text
        assert report.json()["assessment_status"] == "files_validated", report.text
        assert set(report.json()["assessment_files"]) == {"retention_data", "adaptation_data"}
        # Preview itself still does not submit. Actual admission is covered by
        # the HTTP candidate suite with real numerical checks and node spawn.
        assert len(client.get("/jobs").json()["jobs"]) == 1
        assert len(client.get("/production-orders").json()["orders"]) == 1
        assert before == file_bytes(tmp_path / "jobs" / job)
        schema = client.get("/openapi.json").json()["components"]["schemas"]
        for name in ("CandidateParentValidation", "CandidateValidation"):
            description = schema[name]["properties"]["submission_status"]["description"]
            assert "Joint" in description and "not_available" in description
