"""Tiny actual projection identity checks; no fit, rollout, registration or HTTP."""

import copy
import hashlib
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dsnnml.service import pod_projection_worker as worker
from dsnnml.service.pod_projection_build import build_pod_projection
from dsnnml.service.pod_projection_inspection import (
    ProjectionInspectionReport,
    inspect_projection_from_artifacts,
    verify_projection_inspection,
)
from tests.service.test_pod_projection_order import order


def body(tmp_path):
    refs = order(tmp_path)["data_bindings"]
    return dict(source=refs["pod.source"], basis=refs["pod.basis"], trajectory=refs["pod.trajectory"],
                sample_period_seconds=.25)


def released():
    assert worker._SLOT.acquire(blocking=False)
    worker._SLOT.release()


def test_actual_identity_matches_original_bundle_without_rollout_or_source_changes(tmp_path, monkeypatch):
    request = body(tmp_path)
    raw, original = build_pod_projection(request["source"], request["basis"], sample_period_seconds=.25)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    original_request = copy.deepcopy(request)
    def forbidden(*args, **kwargs):
        pytest.fail("identity inspection must not fit or roll out")
    monkeypatch.setattr(np.linalg, "lstsq", forbidden)
    monkeypatch.setattr("dsnnml.models.reduction.pod.PODReducer.fit", forbidden)
    monkeypatch.setattr("dsnnml.models.reduction.pod_projection._ProjectedPODLTI.rollout", forbidden)
    result = inspect_projection_from_artifacts(**request)
    assert ProjectionInspectionReport.model_validate(result).model_dump(mode="json") == result
    assert result["artifact_sha256"] == original["artifact_sha256"] == hashlib.sha256(raw).hexdigest()
    assert result["artifact_bytes"] == len(raw)
    assert result["dimensions"] == dict(states=2, pod_modes=1, inputs=1, outputs=1, steps=3)
    assert result["projection_artifact_identity_verified"] and not result["full_execution_verified"]
    assert not result["training_performed"] and not result["rollout_performed"]
    assert request == original_request
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}


@pytest.mark.parametrize("fault", ["digest", "source_version", "basis_version", "period", "nonorthogonal"])
def test_valid_declarations_do_not_prove_actual_package_identity(tmp_path, fault):
    request = body(tmp_path)
    if fault == "digest":
        request["trajectory"]["metadata"]["projection_sha256"] = "0" * 64
    elif fault.endswith("version"):
        request[fault.split("_")[0]]["version"] = "next-version"
    elif fault == "period":
        request["sample_period_seconds"] = .5
        path = tmp_path / "trajectory.npz"
        with np.load(path, allow_pickle=False) as archive:
            arrays = {key: archive[key] for key in archive.files}
        arrays["times_seconds"] *= 2
        np.savez(path, **arrays)
        request["trajectory"]["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    else:
        path = tmp_path / "basis.npz"
        np.savez(path, basis=np.array([[2.], [0.]]), mean=np.zeros(2))
        request["basis"]["checksum"] = "sha256:" + hashlib.sha256(path.read_bytes()).hexdigest()
    with pytest.raises(ValueError):
        inspect_projection_from_artifacts(**request)


def test_invalid_trajectory_does_not_start_numerical_build(tmp_path, monkeypatch):
    request = body(tmp_path)
    request["trajectory"]["metadata"]["output_alignment"] = "interval_end"
    monkeypatch.setattr("dsnnml.service.pod_projection_build._build_loaded_projection",
                        lambda *args, **kwargs: pytest.fail("reject inputs before build"))
    with pytest.raises(ValueError):
        inspect_projection_from_artifacts(**request)


@pytest.mark.parametrize("fault", ["digest", "version", "metadata", "period", "budget", "rank", "bool_steps",
    "nan", "training", "numeric_false", "numeric_true", "extra", "source_changed", "basis_changed", "trajectory_changed"])
def test_parent_rejects_changed_or_malformed_evidence_without_recomputing(tmp_path, monkeypatch, fault):
    request = body(tmp_path)
    report = inspect_projection_from_artifacts(**request)
    if fault == "digest":
        report["artifact_sha256"] = "0" * 64
    elif fault == "version":
        report["source"]["version"] = "wrong"
    elif fault == "metadata":
        report["basis"]["metadata"] = {"contract_id": "wrong"}
    elif fault == "period":
        report["sample_period_seconds"] = .5
    elif fault == "budget":
        report["budget"]["return_elements"] += 1
    elif fault == "rank":
        report["dimensions"]["pod_modes"] = 3
    elif fault == "bool_steps":
        report["dimensions"]["steps"] = True
    elif fault == "nan":
        report["sample_period_seconds"] = float("nan")
    elif fault == "training":
        report["training_performed"] = True
    elif fault == "numeric_false":
        report["rollout_performed"] = 0
    elif fault == "numeric_true":
        report["projection_artifact_identity_verified"] = 1
    elif fault == "extra":
        report["run_id"] = "not-created"
    else:
        (tmp_path / (fault.split("_")[0] + ".npz")).write_bytes(b"changed after compute")
    monkeypatch.setattr("dsnnml.models.reduction.pod_projection.expm",
                        lambda *args, **kwargs: pytest.fail("parent must not compute"))
    with pytest.raises(ValueError):
        verify_projection_inspection(request, report)


def test_real_child_builds_only_identity_and_cleans_workspace(tmp_path, monkeypatch):
    request = body(tmp_path)
    expected = inspect_projection_from_artifacts(**request)
    original_run, roots = worker.subprocess.run, []
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    def guarded(command, **kwargs):
        assert kwargs["timeout"] == 30 and kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert kwargs["env"]["OMP_NUM_THREADS"] == "1"
        root = Path(command[-1])
        roots.append(root)
        patched = list(command)
        patched[2] = (
            "import onnx\nimport numpy as np\n"
            "from dsnnml.models.reduction.pod import PODReducer\n"
            "from dsnnml.models.reduction.pod_projection import _ProjectedPODLTI\n"
            "def forbidden(*args, **kwargs):\n    raise AssertionError('no fit or rollout')\n"
            "np.linalg.lstsq = forbidden\nPODReducer.fit = forbidden\n"
            "_ProjectedPODLTI.rollout = forbidden\n"
            "from dsnnml.service.pod_projection_worker import main\nmain()\n")
        result = original_run(patched, **kwargs)
        assert {p.name for p in root.iterdir()} == {"request.json", "report.json"}
        return result
    monkeypatch.setattr(worker.subprocess, "run", guarded)
    monkeypatch.setattr("dsnnml.models.reduction.pod_projection.expm",
                        lambda *args, **kwargs: pytest.fail("no parent exponentiation"))
    assert worker.inspect_projection_isolated(**request) == expected
    assert len(roots) == 1 and not roots[0].exists()
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    released()


@pytest.mark.parametrize("fault", ["busy", "timeout", "crash", "oversized", "invalid", "missing"])
def test_worker_errors_sanitized_and_slot_released(tmp_path, monkeypatch, fault):
    request = body(tmp_path)
    roots = []
    if fault == "busy":
        assert worker._SLOT.acquire(blocking=False)
        monkeypatch.setattr(worker.subprocess, "run", lambda *a, **kw: pytest.fail("busy must not spawn"))
    else:
        def failed(command, **kwargs):
            root = Path(command[-1])
            roots.append(root)
            if fault == "timeout":
                raise subprocess.TimeoutExpired("injected", kwargs["timeout"])
            if fault == "oversized":
                (root / "report.json").write_bytes(b" " * (worker.MAX_JSON_BYTES + 1))
            if fault == "invalid":
                (root / "report.json").write_text("{}", encoding="utf-8")
            return subprocess.CompletedProcess(command, 1 if fault == "crash" else 0)
        monkeypatch.setattr(worker.subprocess, "run", failed)
    try:
        with pytest.raises(worker.ProjectionEvaluationError) as error:
            worker.inspect_projection_isolated(**request)
        assert error.value.code == "POD_PROJECTION_INSPECTION_" + {"busy": "BUSY", "timeout": "TIMEOUT"}.get(fault, "INVALID")
        assert str(tmp_path) not in str(error.value)
    finally:
        if fault == "busy":
            worker._SLOT.release()
    assert all(not root.exists() for root in roots)
    released()


@pytest.mark.parametrize("fault", ["source", "basis", "trajectory", "report"])
def test_real_worker_postcompute_tampering_rejected(tmp_path, monkeypatch, fault):
    request = body(tmp_path)
    original_run = worker.subprocess.run
    def altered(command, **kwargs):
        result = original_run(command, **kwargs)
        assert result.returncode == 0
        if fault == "report":
            path = Path(command[-1]) / "report.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            report["trajectory"]["version"] = "substituted"
            path.write_text(json.dumps(report), encoding="utf-8")
        else:
            (tmp_path / (fault + ".npz")).write_bytes(b"changed after child")
        return result
    monkeypatch.setattr(worker.subprocess, "run", altered)
    with pytest.raises(worker.ProjectionEvaluationError) as error:
        worker.inspect_projection_isolated(**request)
    assert error.value.code == "POD_PROJECTION_INSPECTION_INVALID"
    released()
