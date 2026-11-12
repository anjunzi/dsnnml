import copy
import hashlib

import pytest

from dsnnml.service import sensitivity_worker as worker
from tests.inference.test_sensitivity import options, registered, request  # noqa: F401


@pytest.mark.usefixtures("registered")
def test_real_child_and_report_integrity(tmp_path):
    raw = (tmp_path / "linear.onnx").read_bytes()
    digest = hashlib.sha256(raw).hexdigest()
    result = worker.analyze_isolated(raw, digest, request(), options())
    assert result["metrics"]["mu_star"] == pytest.approx([3, 1], abs=1e-5)
    for field in ("model", "plan", "metrics", "ranking", "output_selection"):
        bad = copy.deepcopy(result)
        bad[field] = {} if field != "ranking" else []
        with pytest.raises(ValueError):
            worker.verify_report(bad, digest, request(), options())
    assert (tmp_path / "linear.onnx").read_bytes() == raw


def test_wrong_digest_and_busy_never_spawn(monkeypatch):
    monkeypatch.setattr(worker.subprocess, "Popen", lambda *a, **k: pytest.fail("must not spawn"))
    with pytest.raises(ValueError, match="digest"):
        worker.analyze_isolated(b"bad", "0" * 64, request(), options())
    assert worker._SLOT.acquire(blocking=False)
    try:
        with pytest.raises(RuntimeError, match="busy"):
            worker.analyze_isolated(b"bad", hashlib.sha256(b"bad").hexdigest(), request(), options())
    finally:
        worker._SLOT.release()


def test_invalid_onnx_releases_slot():
    with pytest.raises(ValueError, match="worker failed"):
        worker.analyze_isolated(b"invalid", hashlib.sha256(b"invalid").hexdigest(), request(), options())
    assert worker._SLOT.acquire(blocking=False)
    worker._SLOT.release()


@pytest.mark.parametrize("mode", ["timeout", "cancel"])
def test_child_reaped_and_slot_released(monkeypatch, mode):
    children = []
    original = worker.subprocess.Popen
    def capture(*args, **kwargs):
        child = original(*args, **kwargs)
        children.append(child)
        return child
    monkeypatch.setattr(worker.subprocess, "Popen", capture)
    calls = []
    def cancel():
        calls.append(True)
        if len(calls) > 1:
            raise RuntimeError("test cancel")
    if mode == "timeout":
        monkeypatch.setattr(worker, "TIMEOUT_SECONDS", 0)
    with pytest.raises(TimeoutError if mode == "timeout" else RuntimeError):
        worker.analyze_isolated(b"invalid", hashlib.sha256(b"invalid").hexdigest(), request(), options(),
                               check_cancelled=cancel if mode == "cancel" else None)
    assert len(children) == 1 and children[0].poll() is not None
    assert worker._SLOT.acquire(blocking=False)
    worker._SLOT.release()
