import copy
import hashlib
import json
import subprocess
from types import SimpleNamespace

import numpy as np
import pytest
import torch
from fastapi.testclient import TestClient

from dsnnml.models.cnn_field import CNNFieldConfig, CNNFieldEncoder
from dsnnml.service.app import create_app
from dsnnml.service.candidate_validation import _validate, candidate_validation_report
from dsnnml.service.schemas import IncrementalCandidateSubmit
from tests.service.test_cnn_api import _dataset, _request


@pytest.fixture
def candidate(tmp_path):
    path = tmp_path / "new.npz"
    _dataset(path)
    order = _request(path)
    root = tmp_path / "parent"
    (root / "cnn").mkdir(parents=True)
    (root / "onnx").mkdir()
    parent = {"job_id": "parent", "status": "succeeded", "device": "cpu"}
    (root / "status.json").write_text(json.dumps(parent), encoding="utf-8")
    (root / "order.json").write_text(json.dumps(order), encoding="utf-8")
    model_path = root / "onnx/blackbox_step.onnx"
    model_path.write_bytes(b"not executed by file preflight")
    parameters = order["recipe_snapshot"]["nodes"][0]["parameters"]
    model = CNNFieldEncoder(CNNFieldConfig(in_channels=2, channels=parameters["channels"], n_outputs=2))
    payload = {"schema_version": "1.0", "kind": "inference_snapshot", "component": "CNNFieldEncoder",
               "dataset_sha256": "a" * 64, "parameters": parameters, "state_dict": model.state_dict(),
               "input_mean": torch.zeros(2), "input_scale": torch.ones(2),
               "output_mean": torch.zeros(2), "output_scale": torch.ones(2)}
    torch.save(payload, root / "cnn/cnn_field.pt")
    artifact = next(iter(order["data_bindings"].values()))
    body = IncrementalCandidateSubmit(artifact=artifact, reason="预检测试").model_dump()
    return {"parent": parent, "order_path": str(root / "order.json"), "model_path": str(model_path),
            "body": body}, payload, path


def test_subprocess_preview_is_read_only(candidate, tmp_path):
    request, _, path = candidate
    from pathlib import Path

    files = [path, *[p for p in Path(request["order_path"]).parent.rglob("*") if p.is_file()]]
    before = {p: p.read_bytes() for p in files}
    rng = torch.get_rng_state().clone()
    result = candidate_validation_report(request["parent"], Path(request["order_path"]),
                                         Path(request["model_path"]), request["body"])
    assert result["eligible"], result
    assert result["resolved_device"] == "cpu"
    assert result["assessment_status"] == "not_requested"
    assert result["assessment_files"] == {}
    assert "device_availability" in result["checked"]
    assert "device_capacity" in result["pending_checks"]
    assert result["observed_hashes"]["dataset_sha256"] == hashlib.sha256(path.read_bytes()).hexdigest()
    assert "normalization" in result["checked"]
    assert "onnx_execution" in result["pending_checks"]
    assert "data_provenance_and_release_approval" in result["pending_checks"]
    assert torch.equal(rng, torch.get_rng_state())
    assert all(p.read_bytes() == value for p, value in before.items())
    assert not list(tmp_path.glob("cnn-data-*"))


@pytest.mark.parametrize("defect,code", [
    ("same_dataset", "CANDIDATE_SNAPSHOT_INVALID"), ("scale", "CANDIDATE_SNAPSHOT_INVALID"),
    ("snapshot", "CANDIDATE_SNAPSHOT_INVALID"), ("dtype", "CANDIDATE_SNAPSHOT_INVALID"),
    ("checksum", "CANDIDATE_DATASET_INVALID"), ("remote", "CANDIDATE_DATASET_INVALID"),
    ("format", "CANDIDATE_DATASET_INVALID"), ("contract", "CANDIDATE_DATASET_INVALID"),
    ("nan", "DATASET_NON_FINITE_VALUE"), ("failed", "PARENT_NOT_SUCCEEDED"),
    ("parameters", "CANDIDATE_CONFIGURATION_INVALID"),
])
def test_invalid_candidates_fail_closed(candidate, tmp_path, defect, code):
    from pathlib import Path

    request, payload, path = candidate
    checkpoint = Path(request["order_path"]).parent / "cnn/cnn_field.pt"
    if defect == "same_dataset":
        payload["dataset_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
        torch.save(payload, checkpoint)
    elif defect in ("scale", "dtype"):
        if defect == "scale":
            payload["output_scale"].zero_()
        else:
            key = next(iter(payload["state_dict"]))
            payload["state_dict"][key] = payload["state_dict"][key].double()
        torch.save(payload, checkpoint)
    elif defect == "snapshot":
        checkpoint.write_bytes(b"not a torch archive")
    elif defect == "checksum":
        request["body"]["artifact"]["checksum"] = "b" * 64
    elif defect == "remote":
        request["body"]["artifact"]["uri"] = "https://example.invalid/data.npz"
    elif defect == "format":
        request["body"]["artifact"]["format"] = "csv"
    elif defect == "contract":
        request["body"]["artifact"].setdefault("metadata", {})["contract_id"] = "wrong"
    elif defect == "nan":
        with np.load(path) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays["train_grids"].flat[0] = np.nan
        np.savez(path, **arrays)
        request["body"]["artifact"].pop("checksum", None)
    elif defect == "failed":
        request["parent"]["status"] = "failed"
    else:
        request["body"]["reason"] = " "
    before = copy.deepcopy(request)
    result = _validate(request, tmp_path / "scratch")
    assert not result["eligible"]
    assert result["issues"][0]["code"] == code, result
    assert str(tmp_path) not in json.dumps(result)
    assert request == before
    assert not list((tmp_path / "scratch").glob("cnn-data-*"))


@pytest.mark.parametrize("failure,code", [
    ("busy", "CANDIDATE_VALIDATION_BUSY"), ("timeout", "CANDIDATE_VALIDATION_TIMEOUT"),
    ("crash", "CANDIDATE_VALIDATION_FAILED"), ("large", "CANDIDATE_VALIDATION_TOO_LARGE"),
])
def test_supervisor_failure_and_slot_release(candidate, monkeypatch, failure, code):
    from pathlib import Path

    from dsnnml.service import candidate_validation as module

    request, _, _ = candidate
    if failure == "busy":
        module._SLOT.acquire()
    elif failure == "large":
        monkeypatch.setattr(module, "MAX_REQUEST_BYTES", 1)
    elif failure == "timeout":
        def expired(*args, **kwargs):
            raise subprocess.TimeoutExpired("preview", 45)
        monkeypatch.setattr(module.subprocess, "run", expired)
    else:
        monkeypatch.setattr(module.subprocess, "run", lambda *a, **kw: SimpleNamespace(returncode=1))
    try:
        result = candidate_validation_report(request["parent"], Path(request["order_path"]),
                                             Path(request["model_path"]), request["body"])
        assert not result["eligible"] and result["issues"][0]["code"] == code
    finally:
        if failure == "busy":
            module._SLOT.release()
    assert module._SLOT.acquire(blocking=False)
    module._SLOT.release()


def test_api_request_contract_and_no_job_creation(tmp_path):
    with TestClient(create_app(jobs_dir=tmp_path / "jobs")) as client:
        assert client.post("/jobs/missing/candidates/validate", json={"artifact": {}, "reason": "test"}).status_code == 404
        assert client.post("/jobs/missing/candidates/validate", json={"artifact": {}, "reason": "test", "epochs": True}).status_code == 422
        assert client.get("/jobs").json()["jobs"] == []
        schema = client.get("/openapi.json").json()
        request = schema["paths"]["/jobs/{job_id}/candidates/validate"]["post"]["requestBody"]
        assert request["content"]["application/json"]["schema"]["$ref"].endswith("/IncrementalCandidateSubmit")


def test_actual_timeout_joins_child_and_removes_scratch(candidate, monkeypatch, tmp_path):
    from pathlib import Path

    from dsnnml.service import candidate_validation as module

    request, _, _ = candidate
    processes = []
    real_popen = subprocess.Popen

    def record_process(*args, **kwargs):
        process = real_popen(*args, **kwargs)
        processes.append(process)
        return process

    monkeypatch.setattr(module.subprocess, "Popen", record_process)
    monkeypatch.setattr(module, "TIMEOUT_SECONDS", 0.01)
    monkeypatch.setattr(module.tempfile, "tempdir", str(tmp_path))
    result = candidate_validation_report(request["parent"], Path(request["order_path"]),
                                         Path(request["model_path"]), request["body"])
    assert not result["eligible"]
    assert result["issues"][0]["code"] == "CANDIDATE_VALIDATION_TIMEOUT"
    assert processes and all(process.poll() is not None for process in processes)
    assert not list(tmp_path.glob("dsnnml-candidate-validation-*"))


def test_changed_dataset_during_validation_is_rejected(candidate, tmp_path, monkeypatch):
    from dsnnml.service import candidate_validation as module

    request, _, _ = candidate
    original = module._digest
    calls = []

    def changed(path):
        calls.append(path)
        return original(path) if len(calls) == 1 else "b" * 64

    monkeypatch.setattr(module, "_digest", changed)
    result = _validate(request, tmp_path / "scratch")
    assert not result["eligible"]
    assert result["issues"][0]["code"] == "CANDIDATE_DATASET_INVALID"


@pytest.mark.parametrize("response", ["not-json", "{}", "[]"])
def test_malformed_child_report_fails_closed(candidate, monkeypatch, response):
    from pathlib import Path

    from dsnnml.service import candidate_validation as module

    request, _, _ = candidate

    def fake_run(command, **kwargs):
        Path(command[-1]).write_text(response, encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    result = candidate_validation_report(request["parent"], Path(request["order_path"]),
                                         Path(request["model_path"]), request["body"])
    assert not result["eligible"]
    assert result["issues"][0]["code"] == "CANDIDATE_VALIDATION_FAILED"


def test_parent_changed_after_hashing_is_rejected(candidate, tmp_path, monkeypatch):
    from dsnnml.service import parent_snapshot

    request, _, _ = candidate
    original = parent_snapshot.read_pinned_snapshot

    def changed(parent, spec, component):
        (parent / "cnn/cnn_field.pt").write_bytes(b"changed after prerequisites")
        return original(parent, spec, component)

    monkeypatch.setattr(parent_snapshot, "read_pinned_snapshot", changed)
    result = _validate(request, tmp_path / "scratch")
    assert not result["eligible"]
    assert result["issues"][0]["code"] == "CANDIDATE_SNAPSHOT_INVALID"


@pytest.mark.parametrize("parent_device,requested,available,count,expected,code", [
    ("cpu", None, False, 0, "cpu", None),
    ("cuda:1", None, True, 2, "cuda:1", None),
    ("cuda:1", "cpu", False, 0, "cpu", None),
    ("cpu", " GPU ", True, 1, "cuda:0", None),
    ("cpu", "cuda", True, 1, "cuda:0", None),
    ("cuda:1", None, False, 0, None, "COMPUTE_DEVICE_UNAVAILABLE"),
    ("cpu", "cuda:2", True, 2, None, "COMPUTE_DEVICE_UNAVAILABLE"),
    ("cpu", "mps", True, 2, None, "INVALID_COMPUTE_DEVICE"),
])
def test_device_preflight_uses_admission_rules(candidate, tmp_path, monkeypatch,
                                              parent_device, requested, available, count, expected, code):
    from dsnnml.service.compute_device import ComputeDeviceError, ComputeDeviceRuntime

    request, _, _ = candidate
    request["parent"]["device"] = parent_device
    request["body"]["device"] = requested
    monkeypatch.setattr(ComputeDeviceRuntime, "catalog", lambda self: {
        "cuda_available": available, "cuda_device_count": count, "torch_version": "test",
        "cuda_compiled": available, "cuda_runtime_version": "test", "cuda_unavailable_reason": "private driver details",
        "devices": [{"id": f"cuda:{index}", "available": available} for index in range(count)],
    })
    runtime = ComputeDeviceRuntime()
    if code:
        with pytest.raises(ComputeDeviceError) as exc:
            runtime.resolve(requested or parent_device)
        assert exc.value.code == code
    else:
        assert runtime.resolve(requested or parent_device) == expected
    report = _validate(request, tmp_path / "scratch")
    assert report["resolved_device"] == expected
    assert "device_capacity" in report["pending_checks"]
    if code:
        assert not report["eligible"]
        assert report["issues"][0]["code"] == code
        assert "device_availability" not in report["checked"]
        assert "private driver" not in json.dumps(report)
    else:
        assert report["eligible"], report
        assert "device_availability" in report["checked"]


def test_subprocess_preserves_inherited_device(candidate):
    from pathlib import Path

    request, _, _ = candidate
    request["parent"]["device"] = "invalid-parent-device"
    result = candidate_validation_report(request["parent"], Path(request["order_path"]),
                                         Path(request["model_path"]), request["body"])
    assert not result["eligible"]
    assert result["issues"][0]["code"] == "INVALID_COMPUTE_DEVICE"


def test_unexpected_device_probe_failure_is_sanitized(candidate, tmp_path, monkeypatch):
    from dsnnml.service.compute_device import ComputeDeviceRuntime

    request, _, _ = candidate
    request["body"]["device"] = "cuda"

    def broken(self):
        raise RuntimeError("private driver path")

    monkeypatch.setattr(ComputeDeviceRuntime, "catalog", broken)
    result = _validate(request, tmp_path / "scratch")
    assert not result["eligible"]
    assert result["resolved_device"] is None
    assert result["issues"][0]["code"] == "CANDIDATE_DEVICE_CHECK_FAILED"
    assert "private" not in json.dumps(result)


@pytest.fixture
def assessment_candidate(candidate, tmp_path):
    from dsnnml.domain.artifacts import ArtifactRef

    request, payload, _ = candidate
    spec = {}
    paths = {}
    for role in ("retention_data", "adaptation_data"):
        path = tmp_path / (role + ".npz")
        _dataset(path)
        paths[role] = path
        spec[role] = ArtifactRef.from_local_file(role, path, kind="dataset", format="npz", metadata={
            "contract_id": "grid-supervised-v1", "dataset_version": "v1",
            "input_variables": payload["parameters"]["input_variables"],
            "output_variables": payload["parameters"]["output_variables"],
        }).to_dict()
    request["body"]["assessment"] = spec
    return request, paths, payload["parameters"]


def test_assessment_preflight_never_runs_models(assessment_candidate, tmp_path, monkeypatch):
    import onnxruntime

    request, paths, _ = assessment_candidate
    before = {role: path.read_bytes() for role, path in paths.items()}

    def forbidden(*args, **kwargs):
        pytest.fail("file preflight must not create an inference session")

    monkeypatch.setattr(onnxruntime, "InferenceSession", forbidden)
    report = _validate(request, tmp_path / "scratch")
    assert report["eligible"], report
    assert report["assessment_status"] == "files_validated"
    assert set(report["assessment_files"]) == set(paths)
    for role, path in paths.items():
        assert report["assessment_files"][role]["test_samples"] == 4
        assert report["assessment_files"][role]["checksum"] == request["body"]["assessment"][role]["checksum"]
        assert role + "_files" in report["checked"]
        assert path.read_bytes() == before[role]
    assert "assessment_data_execution" in report["pending_checks"]
    assert "data_provenance_and_release_approval" in report["pending_checks"]
    assert not list((tmp_path / "scratch").glob("cnn-data-*"))


@pytest.mark.parametrize("role", ["retention_data", "adaptation_data"])
@pytest.mark.parametrize("defect", ["missing", "checksum", "remote", "nan", "shape", "axis"])
def test_assessment_preflight_rejects_invalid_data(assessment_candidate, tmp_path, role, defect):
    request, paths, _ = assessment_candidate
    value = request["body"]["assessment"][role]
    path = paths[role]
    if defect == "missing":
        path.unlink()
    elif defect == "checksum":
        value["checksum"] = "sha256:" + "0" * 64
    elif defect == "remote":
        value["uri"] = "https://example.invalid/evaluation.npz"
    elif defect == "axis":
        value["metadata"]["input_variables"] = ["wrong"]
    else:
        with np.load(path) as archive:
            arrays = {key: archive[key] for key in archive.files}
        if defect == "nan":
            arrays["test_targets"].flat[0] = np.nan
        else:
            arrays["test_grids"] = arrays["test_grids"][:, :, :-1, :]
        np.savez(path, **arrays)
        value["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    report = _validate(request, tmp_path / "scratch")
    assert not report["eligible"]
    assert report["assessment_status"] == "not_checked"
    code = "CANDIDATE_CONFIGURATION_INVALID" if defect == "axis" else "CANDIDATE_" + role.upper() + "_INVALID"
    assert report["issues"][0]["code"] == code, report
    assert role not in report["assessment_files"]
    assert str(tmp_path) not in json.dumps(report)
    assert not list((tmp_path / "scratch").glob("cnn-data-*"))


def test_assessment_reader_detects_mid_read_change_and_cleans_up(assessment_candidate, tmp_path):
    from dsnnml.service.candidate_assessment import open_assessment_dataset

    request, paths, parameters = assessment_candidate
    with pytest.raises(ValueError, match="changed"):
        with open_assessment_dataset(request["body"]["assessment"]["retention_data"], parameters,
                                     workspace=tmp_path / "scratch"):
            paths["retention_data"].write_bytes(b"replaced after read")
    assert not list((tmp_path / "scratch").glob("cnn-data-*"))


def test_supervisor_rejects_unchecked_assessment_success(assessment_candidate, monkeypatch):
    from pathlib import Path

    from dsnnml.service import candidate_validation as module

    request, _, _ = assessment_candidate

    def fake_run(command, **kwargs):
        result = module._report(request["parent"]["job_id"], True)
        result["eligible"] = True
        Path(command[-1]).write_text(json.dumps(result), encoding="utf-8")
        return SimpleNamespace(returncode=0)

    monkeypatch.setattr(module.subprocess, "run", fake_run)
    result = candidate_validation_report(request["parent"], Path(request["order_path"]),
                                         Path(request["model_path"]), request["body"])
    assert not result["eligible"]
    assert result["issues"][0]["code"] == "CANDIDATE_VALIDATION_FAILED"
