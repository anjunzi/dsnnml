"""Real tiny CPU worker plus injected transport failures; no GPU/long training."""

import json
import subprocess
from pathlib import Path

import pytest

from dsnnml.service import pod_projection_worker as worker
from dsnnml.service.pod_identification_execution import build_from_artifacts
from tests.service.test_pod_identification_execution import sources


def test_real_worker_matches_inprocess_and_preserves_inputs(tmp_path):
    refs = sources(tmp_path)
    before = {path.name: path.read_bytes() for path in tmp_path.iterdir()}
    expected = build_from_artifacts(*refs, sample_period_seconds=.25)
    actual = worker.identify_isolated(*refs, sample_period_seconds=.25)
    assert actual == expected
    assert before == {path.name: path.read_bytes() for path in tmp_path.iterdir()}


def test_real_worker_bad_source_is_sanitized(tmp_path):
    refs = sources(tmp_path)
    (tmp_path / "training.npz").write_bytes(b"changed")
    with pytest.raises(worker.ProjectionEvaluationError) as error:
        worker.identify_isolated(*refs, sample_period_seconds=.25)
    assert error.value.code == "POD_IDENTIFICATION_INVALID"
    assert str(tmp_path) not in str(error.value)
    assert worker._SLOT.acquire(blocking=False)
    worker._SLOT.release()


@pytest.mark.parametrize("fault", ["busy", "timeout", "crash"])
def test_shared_slot_and_failures(tmp_path, monkeypatch, fault):
    refs = sources(tmp_path)
    if fault == "busy":
        assert worker._SLOT.acquire(blocking=False)
    else:
        def fail(*args, **kwargs):
            assert kwargs["env"]["CUDA_VISIBLE_DEVICES"] == ""
            if fault == "timeout":
                raise subprocess.TimeoutExpired("injected", kwargs["timeout"])
            return subprocess.CompletedProcess(args[0], 1)
        monkeypatch.setattr(worker.subprocess, "run", fail)
    try:
        with pytest.raises(worker.ProjectionEvaluationError) as error:
            worker.identify_isolated(*refs, sample_period_seconds=.25)
        assert error.value.code == "POD_IDENTIFICATION_" + {"busy": "BUSY", "timeout": "TIMEOUT", "crash": "INVALID"}[fault]
    finally:
        if fault == "busy":
            worker._SLOT.release()
    assert worker._SLOT.acquire(blocking=False)
    worker._SLOT.release()


@pytest.mark.parametrize("fault", ["source_changed_after_compute", "report_changed"])
def test_parent_rejects_changed_evidence_after_real_worker(tmp_path, monkeypatch, fault):
    refs = sources(tmp_path)
    run = worker.subprocess.run

    def altered(*args, **kwargs):
        result = run(*args, **kwargs)
        assert result.returncode == 0
        if fault == "source_changed_after_compute":
            (tmp_path / "training.npz").write_bytes(b"changed after worker read")
        else:
            path = Path(args[0][-1]) / "report.json"
            report = json.loads(path.read_text(encoding="utf-8"))
            report["training"][0]["version"] = "wrong"
            path.write_text(json.dumps(report), encoding="utf-8")
        return result

    monkeypatch.setattr(worker.subprocess, "run", altered)
    with pytest.raises(worker.ProjectionEvaluationError) as error:
        worker.identify_isolated(*refs, sample_period_seconds=.25)
    assert error.value.code == "POD_IDENTIFICATION_INVALID"
    assert worker._SLOT.acquire(blocking=False)
    worker._SLOT.release()
