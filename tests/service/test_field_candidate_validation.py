"""Real tiny CPU parents; preview never trains, executes ONNX or probes a GPU."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.app import create_app
from dsnnml.service.candidate_validation import _validate
from dsnnml.service.schemas import IncrementalCandidateSubmit
from tests.service.test_field_candidate_runtime import inherited, produced  # noqa: F401


@pytest.fixture
def preview(produced):  # noqa: F811
    _, _, artifact, parent = produced
    body = IncrementalCandidateSubmit(artifact=artifact, reason="新增试验工况预检", device="cpu",
        assessment={"retention_data": artifact, "adaptation_data": artifact}).model_dump()
    return {"parent": {"job_id": parent.name, "status": "succeeded", "device": "cpu"},
        "order_path": str(parent / "order.json"), "model_path": str(parent / "onnx/blackbox_step.onnx"), "body": body}


def files(root):
    return {p: p.read_bytes() for p in root.rglob("*") if p.is_file()}


def forbidden(*args, **kwargs):
    raise AssertionError("preview must not train, execute models or probe a GPU")


def test_preview_validates_fields_without_model_execution(preview, tmp_path, monkeypatch):
    import onnxruntime

    from dsnnml.models.field_surrogate import FieldSurrogate
    from dsnnml.models.reduction import PODReducer, RBFLifter
    from dsnnml.service.compute_device import ComputeDeviceRuntime

    for owner, name in ((FieldSurrogate, "assemble"), (FieldSurrogate, "forward"),
                        (PODReducer, "fit"), (RBFLifter, "fit"), (torch.optim, "AdamW"),
                        (onnxruntime, "InferenceSession"), (ComputeDeviceRuntime, "catalog"),
                        (torch.cuda, "is_available"), (torch.cuda, "device_count")):
        monkeypatch.setattr(owner, name, forbidden)
    before = files(Path(preview["order_path"]).parent.parent)
    rng = torch.get_rng_state().clone()
    report = _validate(preview, tmp_path / "scratch")
    assert report["eligible"], report
    assert report["submission_status"] == "conditional"
    assert report["assessment_status"] == "files_validated"
    for value in report["assessment_files"].values():
        assert value["test_windows"] == 5 and value["test_samples"] == 10
        assert value["sample_unit"] == "window_step"
    assert {"onnx_execution", "training_and_quality",
            "data_provenance_and_release_approval"} <= set(report["pending_checks"])
    assert "frozen_parent_pod_rbf" in report["checked"]
    assert "submission_prerequisites" in report["checked"]
    assert torch.equal(rng, torch.get_rng_state())
    assert files(Path(preview["order_path"]).parent.parent) == before
    assert not (tmp_path / "scratch").exists()
    assert preview["body"]["artifact"]["uri"] not in json.dumps(report)


def test_http_preview_runs_timed_child_without_creating_tasks(preview):
    root = Path(preview["order_path"]).parent
    with TestClient(create_app(jobs_dir=root.parent, runner=forbidden)) as client:
        before_jobs = client.get("/jobs").json()
        before_parent = files(root)
        result = client.post("/jobs/" + root.name + "/candidates/validate", json=preview["body"])
        assert result.status_code == 200, result.text
        assert result.json()["eligible"], result.text
        assert result.json()["submission_status"] == "conditional"
        assert result.json()["assessment_status"] == "files_validated"
        prerequisite = client.get("/jobs/" + root.name + "/candidate-parent-validation").json()
        assert prerequisite["eligible"] and not prerequisite["issues"]
        assert client.get("/jobs").json() == before_jobs
        assert files(root) == before_parent
        schema = client.get("/openapi.json").json()["components"]["schemas"]
        assert "submission_status" in schema["CandidateValidation"]["properties"]
        assert "FieldSurrogate" in schema["IncrementalCandidateSubmit"]["properties"]["artifact"]["description"]


def test_preview_accepts_owned_inherited_parent(inherited, tmp_path):  # noqa: F811
    # The ordinary parent and candidate weights are real; candidate completion
    # publication is the explicitly simulated fixture from the internal tests.
    parent, _, _, artifact, _, _, _ = inherited
    request = {"parent": {"job_id": parent.name, "status": "succeeded", "device": "cpu"},
        "order_path": str(parent / "order.json"), "model_path": str(parent / "onnx/blackbox_step.onnx"),
        "body": IncrementalCandidateSubmit(artifact=artifact, reason="下一代候选预检").model_dump()}
    before = files(parent)
    result = _validate(request, tmp_path / "scratch")
    assert result["eligible"] and result["submission_status"] == "conditional", result
    assert result["assessment_status"] == "not_requested"
    assert files(parent) == before


@pytest.mark.parametrize("device,code", [("gpu", "COMPUTE_DEVICE_UNSUPPORTED"),
    ("cuda:0", "COMPUTE_DEVICE_UNSUPPORTED"), ("mps", "INVALID_COMPUTE_DEVICE")])
def test_non_cpu_is_rejected_without_hardware_probe(preview, tmp_path, monkeypatch, device, code):
    from dsnnml.service.compute_device import ComputeDeviceRuntime

    request = copy.deepcopy(preview)
    request["body"]["device"] = device
    monkeypatch.setattr(ComputeDeviceRuntime, "catalog", forbidden)
    monkeypatch.setattr(torch.cuda, "is_available", forbidden)
    result = _validate(request, tmp_path)
    assert not result["eligible"] and result["issues"][0]["code"] == code
    assert result["resolved_device"] is None


@pytest.mark.parametrize("defect", ["checksum", "remote", "axis", "nan", "coords", "same_training", "budget", "failed"])
def test_training_file_and_configuration_rejections(preview, tmp_path, defect):
    request = copy.deepcopy(preview)
    artifact = request["body"]["artifact"]
    code = "CANDIDATE_DATASET_INVALID"
    if defect == "checksum":
        artifact["checksum"] = "sha256:" + "0" * 64
    elif defect == "remote":
        artifact["uri"] = "https://example.invalid/fields.npz"
    elif defect == "axis":
        artifact["metadata"]["condition_variables"].reverse()
    elif defect in {"nan", "coords"}:
        with np.load(artifact["uri"]) as archive:
            arrays = {key: archive[key] for key in archive.files}
        if defect == "nan":
            arrays["coarse_fields"][0, 0] = np.nan
        else:
            arrays["coarse_coords"] = arrays["coarse_coords"][::-1].copy()
        path = tmp_path / "invalid.npz"
        np.savez(path, **arrays)
        artifact.update(uri=str(path), checksum="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest())
    elif defect == "same_training":
        order = json.loads(Path(request["order_path"]).read_text(encoding="utf-8"))
        path = ArtifactRef.from_value(order["data_bindings"]["surrogate.training_data"]).local_path()
        artifact.update(uri=str(path), checksum="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest())
    elif defect == "budget":
        request["body"]["epochs"] = True
        code = "CANDIDATE_CONFIGURATION_INVALID"
    else:
        request["parent"]["status"] = "failed"
        code = "PARENT_NOT_SUCCEEDED"
    result = _validate(request, tmp_path / "scratch")
    assert not result["eligible"] and result["issues"][0]["code"] == code, result
    assert str(tmp_path) not in json.dumps(result)


@pytest.mark.parametrize("role", ["retention_data", "adaptation_data"])
@pytest.mark.parametrize("defect", ["checksum", "axis", "coords", "nan", "remote", "too_few_rows"])
def test_assessment_files_fail_closed_by_role(preview, tmp_path, role, defect):
    request = copy.deepcopy(preview)
    artifact = request["body"]["assessment"][role]
    if defect == "checksum":
        artifact["checksum"] = "sha256:" + "0" * 64
    elif defect == "axis":
        artifact["metadata"]["field_variables"] = ["wrong"]
    elif defect == "remote":
        artifact["uri"] = "https://example.invalid/fields.npz"
    else:
        with np.load(artifact["uri"]) as archive:
            arrays = {key: archive[key] for key in archive.files}
        if defect == "coords":
            arrays["dense_coords"] = arrays["dense_coords"][::-1].copy()
        elif defect == "nan":
            arrays["dense_fields"][-1, 0] = np.nan
        else:
            arrays = {key: value[:8] if key in {"conditions", "coarse_fields", "dense_fields"} else value
                      for key, value in arrays.items()}
        path = tmp_path / "invalid-assessment.npz"
        np.savez(path, **arrays)
        artifact.update(uri=str(path), checksum="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest())
    result = _validate(request, tmp_path / "scratch")
    assert not result["eligible"], result
    assert result["issues"][0]["code"] == "CANDIDATE_" + role.upper() + "_INVALID", result
    assert result["assessment_status"] == "not_checked"
    assert role not in result["assessment_files"]
    assert str(tmp_path) not in json.dumps(result)


@pytest.mark.parametrize("scope", ["training", "assessment"])
def test_assessment_work_budget_is_shared_with_runtime(preview, tmp_path, monkeypatch, scope):
    from dsnnml.service import field_candidate_assessment

    monkeypatch.setattr(field_candidate_assessment, "MAX_TEST_STEPS", 9)
    request = copy.deepcopy(preview)
    if scope == "assessment":
        artifact = request["body"]["artifact"]
        with np.load(artifact["uri"]) as archive:
            arrays = {key: archive[key] if key.endswith("coords") else archive[key][:30] for key in archive.files}
        path = tmp_path / "shorter-training.npz"
        np.savez(path, **arrays)
        artifact.update(uri=str(path), checksum="sha256:" + hashlib.sha256(path.read_bytes()).hexdigest())
    result = _validate(request, tmp_path)
    assert not result["eligible"]
    assert result["issues"][0]["code"] == ("CANDIDATE_RETENTION_DATA_INVALID" if scope == "assessment" else "CANDIDATE_DATASET_INVALID")


def test_assessment_mutation_on_reader_exit_is_not_reported_valid(preview, tmp_path, monkeypatch):
    from dsnnml.service import field_candidate_data

    request = copy.deepcopy(preview)
    artifact = request["body"]["assessment"]["retention_data"]
    path = tmp_path / "changing.npz"
    path.write_bytes(Path(artifact["uri"]).read_bytes())
    artifact["uri"] = str(path)
    original = field_candidate_data._digest
    reads = []

    def changed(file_path, check):
        if Path(file_path) == path:
            reads.append(file_path)
            if len(reads) == 3:
                return "0" * 64
        return original(file_path, check)

    monkeypatch.setattr(field_candidate_data, "_digest", changed)
    result = _validate(request, tmp_path / "scratch")
    assert len(reads) == 3
    assert not result["eligible"] and result["assessment_status"] == "not_checked"
    assert "retention_data" not in result["assessment_files"]
    assert result["issues"][0]["code"] == "CANDIDATE_RETENTION_DATA_INVALID"


def test_field_preview_timeout_joins_child_and_keeps_parent(preview, tmp_path, monkeypatch):
    import subprocess

    from dsnnml.service import candidate_validation

    processes = []
    real_popen = subprocess.Popen

    def record(*args, **kwargs):
        child = real_popen(*args, **kwargs)
        processes.append(child)
        return child

    root = Path(preview["order_path"]).parent
    before = files(root)
    monkeypatch.setattr(candidate_validation, "TIMEOUT_SECONDS", .01)
    monkeypatch.setattr(candidate_validation.subprocess, "Popen", record)
    monkeypatch.setattr(candidate_validation.tempfile, "tempdir", str(tmp_path))
    result = candidate_validation.candidate_validation_report(preview["parent"], Path(preview["order_path"]),
        Path(preview["model_path"]), preview["body"])
    assert result["issues"][0]["code"] == "CANDIDATE_VALIDATION_TIMEOUT"
    assert processes and all(child.poll() is not None for child in processes)
    assert not list(tmp_path.glob("dsnnml-candidate-validation-*"))
    assert files(root) == before


def test_invalid_assessment_stops_worker_before_training_or_files(produced, tmp_path, monkeypatch):  # noqa: F811
    from dsnnml.service import field_candidate_execution
    from dsnnml.service.field_candidate_assessment import FieldAssessmentDataError

    workspace, recipe, artifact, parent = produced
    recipe = copy.deepcopy(recipe)
    bad = copy.deepcopy(artifact)
    bad["checksum"] = "sha256:" + "0" * 64
    recipe["nodes"][0]["parameters"]["incremental"]["assessment"] = {
        "retention_data": bad, "adaptation_data": artifact}
    target = workspace.parent / "must-not-train"
    before = files(parent)
    monkeypatch.setattr(field_candidate_execution, "fit_field_candidate", forbidden)
    with pytest.raises(FieldAssessmentDataError):
        field_candidate_execution.execute_field_candidate(target, recipe, artifact, candidate_id="no-training",
            node_id="surrogate", execution_fingerprint="d" * 64)
    assert not target.exists()
    assert files(parent) == before
