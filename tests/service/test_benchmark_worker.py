import copy
import hashlib
from pathlib import Path

import pytest

from dsnnml.service import benchmark_worker as worker
from dsnnml.service.sensitivity_source import _digest
from tests.inference import test_sensitivity as fixtures
from tests.inference.test_benchmark import case


def source(tmp_path):
    fixtures.registered.__wrapped__(tmp_path)
    raw = (tmp_path / "linear.onnx").read_bytes()
    return raw, hashlib.sha256(raw).hexdigest(), [case()]


def test_real_worker_and_forged_verdict_refused(tmp_path):
    raw, digest, cases = source(tmp_path)
    report = worker.benchmark_isolated(raw, digest, cases)
    assert report["report"]["all_passed"]
    assert report["model_execution_verified"] and not report["dataset_binding_verified"]
    for field in ("metric", "case", "overall", "selection"):
        changed = copy.deepcopy(report)
        if field == "metric":
            changed["report"]["cases"][0]["metric_results"][0]["passed"] = False
        elif field == "case":
            changed["report"]["cases"][0]["passed"] = False
        elif field == "overall":
            changed["report"]["all_passed"] = False
        else:
            changed["selections"][0]["output_index"] = 1
        changed["report_sha256"] = _digest({k: v for k, v in changed.items() if k != "report_sha256"})
        with pytest.raises(ValueError):
            worker.verify_report(changed, digest, cases)


@pytest.mark.parametrize("mode", ["timeout", "cancel"])
def test_child_reaped_and_slot_released(tmp_path, monkeypatch, mode):
    raw, digest, cases = source(tmp_path)
    children, roots = [], []
    original = worker.subprocess.Popen
    def record(*args, **kwargs):
        child = original(*args, **kwargs)
        children.append(child)
        roots.append(Path(args[0][-1]))
        return child
    monkeypatch.setattr(worker.subprocess, "Popen", record)
    if mode == "timeout":
        monkeypatch.setattr(worker, "TIMEOUT_SECONDS", 0)
    def check():
        if children and mode == "cancel":
            raise RuntimeError("test cancel")
    with pytest.raises(TimeoutError if mode == "timeout" else RuntimeError):
        worker.benchmark_isolated(raw, digest, cases, check_cancelled=check)
    assert children and all(c.poll() is not None for c in children)
    assert all(not root.exists() for root in roots)
    assert worker._SLOT.acquire(blocking=False)
    worker._SLOT.release()


def test_bad_digest_and_busy_slot(tmp_path):
    raw, digest, cases = source(tmp_path)
    with pytest.raises(ValueError, match="digest"):
        worker.benchmark_isolated(raw + b"x", digest, cases)
    assert worker._SLOT.acquire(blocking=False)
    try:
        with pytest.raises(RuntimeError, match="busy"):
            worker.benchmark_isolated(raw, digest, cases)
    finally:
        worker._SLOT.release()


def test_invalid_model_rejected_in_child():
    raw = b"not onnx"
    with pytest.raises(ValueError, match="evaluation failed"):
        worker.benchmark_isolated(raw, hashlib.sha256(raw).hexdigest(), [case()])
