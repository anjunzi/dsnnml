import copy
from pathlib import Path

import pytest

from dsnnml.service import transition_worker as worker
from dsnnml.service.sensitivity_source import _digest
from tests.inference.test_transition import setup


def source(tmp_path):
    _, refs = setup(tmp_path)
    body = dict(high=refs[0], low=refs[1], inputs=[[1.], [1.], [1.]], times=[0., .5, 1.],
                window=dict(t_start=0., t_end=1., smoothness="c2"))
    return (tmp_path / "high.onnx").read_bytes(), (tmp_path / "low.onnx").read_bytes(), body


def test_actual_child_and_forged_blend(tmp_path):
    high, low, body = source(tmp_path)
    report = worker.transition_isolated(high, low, body)
    assert report["outputs"] == [[11.], [7.], [3.]]
    for key in ("outputs", "high_weights", "physical_semantics_verified"):
        bad = copy.deepcopy(report)
        if key == "outputs":
            bad[key][1][0] = 99.
        elif key == "high_weights":
            bad[key][1] = .1
        else:
            bad[key] = True
        bad["report_sha256"] = _digest({k: v for k, v in bad.items() if k != "report_sha256"})
        with pytest.raises(ValueError):
            worker.verify_report(bad, body)


@pytest.mark.parametrize("mode", ["cancel", "timeout"])
def test_reap_child_and_release_slot(tmp_path, monkeypatch, mode):
    high, low, body = source(tmp_path)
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
            raise RuntimeError("canceled")

    with pytest.raises(TimeoutError if mode == "timeout" else RuntimeError):
        worker.transition_isolated(high, low, body, check_cancelled=check)
    assert children and all(c.poll() is not None for c in children)
    assert all(not path.exists() for path in roots)
    assert worker._SLOT.acquire(blocking=False)
    worker._SLOT.release()


def test_bad_digest_and_busy(tmp_path):
    high, low, body = source(tmp_path)
    with pytest.raises(ValueError, match="digest"):
        worker.transition_isolated(high, low + b"bad", body)
    assert worker._SLOT.acquire(blocking=False)
    try:
        with pytest.raises(RuntimeError, match="busy"):
            worker.transition_isolated(high, low, body)
    finally:
        worker._SLOT.release()
