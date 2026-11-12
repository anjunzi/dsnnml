"""Actual tiny no-fit CPU child, fixed evidence, and bounded failure handling."""

import copy
import json
import subprocess
from pathlib import Path

import numpy as np
import pytest

from dsnnml.service import pod_projection_worker as worker
from dsnnml.service.pod_identification_execution import inspect_identification_from_artifacts
from dsnnml.service.pod_identification_inspection import verify_inspection_report
from tests.service.test_pod_identification_execution import sources


def body(tmp_path):
    basis, training, evaluation = sources(tmp_path)
    return dict(basis=basis, training=training, evaluation=evaluation, sample_period_seconds=.25)


def released():
    assert worker._SLOT.acquire(blocking=False)
    worker._SLOT.release()


def test_real_child_never_fits_parent_never_decomposes_and_temp_files_are_removed(tmp_path, monkeypatch):
    request = body(tmp_path)
    expected = inspect_identification_from_artifacts(**request)
    before = {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    original_run, roots = worker.subprocess.run, []

    def guarded(command, **kwargs):
        assert kwargs["timeout"] == 30
        assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
        assert kwargs["env"]["OMP_NUM_THREADS"] == "1"
        root = Path(command[-1])
        roots.append(root)
        patched = list(command)
        patched[2] = (
            "import onnx\nimport numpy as np\n"
            "from dsnnml.models.reduction import pod_identification as numeric\n"
            "def forbidden(*args, **kwargs):\n    raise AssertionError('inspection must not fit or predict')\n"
            "np.linalg.lstsq = forbidden\nnumeric._IdentifiedPOD.__init__ = forbidden\n"
            "numeric._IdentifiedPOD.rollout = forbidden\n"
            "from dsnnml.service.pod_projection_worker import main\nmain()\n")
        result = original_run(patched, **kwargs)
        assert {p.name for p in root.iterdir()} == {"request.json", "report.json"}
        return result

    monkeypatch.setattr(worker.subprocess, "run", guarded)
    monkeypatch.setattr(np.linalg, "svd", lambda *args, **kwargs: pytest.fail("parent must not run SVD"))
    actual = worker.inspect_identification_isolated(**request)
    assert actual == expected
    assert len(roots) == 1 and not roots[0].exists()
    assert before == {p.name: p.read_bytes() for p in tmp_path.iterdir()}
    released()


@pytest.mark.parametrize("fault", ["source_changed", "report_source", "report_shape", "period", "rank",
    "true_training", "numeric_false", "extra", "nan", "bool_count"])
def test_parent_rejects_bad_report_without_repeating_numerics(tmp_path, monkeypatch, fault):
    request = body(tmp_path)
    report = inspect_identification_from_artifacts(**request)
    if fault == "source_changed":
        (tmp_path / "training.npz").write_bytes(b"changed after compute")
    elif fault == "report_source":
        report["training"][0]["version"] = "changed"
    elif fault == "report_shape":
        report["evaluation"] = []
    elif fault == "period":
        report["design"]["sample_period_seconds"] = .5
    elif fault == "rank":
        report["design"]["design_width"] = 4
    elif fault == "true_training":
        report["training_performed"] = True
    elif fault == "numeric_false":
        report["full_execution_verified"] = 0  # Literal false must not accept integer zero.
    elif fault == "extra":
        report["run_id"] = "not-created"
    elif fault == "nan":
        report["design"]["scaled_condition_number"] = float("nan")
    else:
        report["design"]["trajectory_count"] = True
    monkeypatch.setattr(np.linalg, "svd", lambda *args, **kwargs: pytest.fail("parent must not decompose"))
    with pytest.raises(ValueError):
        verify_inspection_report(request, report)


@pytest.mark.parametrize("fault", ["busy", "timeout", "crash", "oversized_report", "invalid_report", "missing_report"])
def test_failures_sanitized_and_slot_released(tmp_path, monkeypatch, fault):
    request = body(tmp_path)
    if fault == "busy":
        assert worker._SLOT.acquire(blocking=False)
        monkeypatch.setattr(worker.subprocess, "run", lambda *args, **kwargs: pytest.fail("busy must not spawn"))
    else:
        def failed(command, **kwargs):
            if fault == "timeout":
                raise subprocess.TimeoutExpired("injected", kwargs["timeout"])
            if fault == "crash":
                return subprocess.CompletedProcess(command, 1)
            root = Path(command[-1])
            if fault == "oversized_report":
                (root / "report.json").write_bytes(b" " * (worker.MAX_JSON_BYTES + 1))
            elif fault == "invalid_report":
                (root / "report.json").write_text("{}", encoding="utf-8")
            return subprocess.CompletedProcess(command, 0)
        monkeypatch.setattr(worker.subprocess, "run", failed)
    try:
        with pytest.raises(worker.ProjectionEvaluationError) as error:
            worker.inspect_identification_isolated(**request)
        suffix = {"busy": "BUSY", "timeout": "TIMEOUT"}.get(fault, "INVALID")
        assert error.value.code == "POD_IDENTIFICATION_INSPECTION_" + suffix
        assert str(tmp_path) not in str(error.value)
    finally:
        if fault == "busy":
            worker._SLOT.release()
    released()


def test_real_timeout_terminates_child_and_removes_workspace(tmp_path, monkeypatch):
    request = body(tmp_path)
    original_run, roots = worker.subprocess.run, []
    monkeypatch.setattr(worker, "TIMEOUT_SECONDS", .05)

    def delayed(command, **kwargs):
        roots.append(Path(command[-1]))
        patched = list(command)
        patched[2] = "import time; time.sleep(5)"
        return original_run(patched, **kwargs)

    monkeypatch.setattr(worker.subprocess, "run", delayed)
    with pytest.raises(worker.ProjectionEvaluationError) as error:
        worker.inspect_identification_isolated(**request)
    assert error.value.code == "POD_IDENTIFICATION_INSPECTION_TIMEOUT"
    assert len(roots) == 1 and not roots[0].exists()
    released()


@pytest.mark.parametrize("fault", ["bytes", "metadata"])
def test_changes_after_real_compute_rejected(tmp_path, monkeypatch, fault):
    request = body(tmp_path)
    original = copy.deepcopy(request)
    original_run = worker.subprocess.run

    def altered(command, **kwargs):
        result = original_run(command, **kwargs)
        assert result.returncode == 0
        if fault == "bytes":
            (tmp_path / "evaluation.npz").write_bytes(b"changed")
        else:
            path = Path(command[-1]) / "report.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            report["basis"]["metadata"]["coordinate_frame"] = "other"
            path.write_text(json.dumps(report), encoding="utf-8")
        return result

    monkeypatch.setattr(worker.subprocess, "run", altered)
    with pytest.raises(worker.ProjectionEvaluationError) as error:
        worker.inspect_identification_isolated(**request)
    assert error.value.code == "POD_IDENTIFICATION_INSPECTION_INVALID"
    assert request == original
    released()
