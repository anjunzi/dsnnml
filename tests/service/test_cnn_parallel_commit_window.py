"""Synthetic committed bytes only; no Torch loading, training or exit proof."""

import json

import pytest

from dsnnml.service.cnn_parallel_commit_window import observe_parallel_commit_window
from tests.service.test_cnn_parallel_journal import evidence, journal, source_context


def test_observe_unacknowledged_save_without_mutating_journal(tmp_path):
    instance = journal(tmp_path)
    instance.reserve(1)
    evidence(instance, 1, epoch=1)
    original = instance.path.read_bytes()
    result = observe_parallel_commit_window(instance.attempt, source_context(), instance.state)
    assert result["observations"][0]["trial"] == 1
    assert result["observations"][0]["checkpoint_pointer"]["manifest"]["completed_epoch"] == 1
    assert result["recovery_authorized"] is False
    assert instance.path.read_bytes() == original
    instance.record_progress(1)
    evidence(instance, 1, epoch=2)
    result = observe_parallel_commit_window(instance.attempt, source_context(), instance.state)
    assert result["observations"][0]["checkpoint_pointer"]["manifest"]["completed_epoch"] == 2


@pytest.mark.parametrize("fault", ["unreserved", "regressed", "replaced", "identity", "bytes", "size"])
def test_bad_commit_window_rejected(tmp_path, fault):
    instance = journal(tmp_path)
    if fault != "unreserved":
        instance.reserve(1)
    _, payload = evidence(instance, 1, epoch=2 if fault == "regressed" else 1)
    if fault in {"regressed", "replaced"}:
        instance.record_progress(1)
    manifest_path = next(payload.parent.glob("*-resume.json"))
    manifest = json.loads(manifest_path.read_bytes())
    if fault == "regressed":
        manifest["completed_epoch"] = 1
    elif fault == "replaced":
        manifest["extra"] = "same progress different generation"
    elif fault == "identity":
        manifest["execution_fingerprint"] = "b" * 64
    elif fault == "bytes":
        payload.write_bytes(b"changed")
    elif fault == "size":
        manifest["size_bytes"] = 513 * 1024 * 1024
    manifest_path.write_text(json.dumps(manifest), encoding="utf-8")
    with pytest.raises(ValueError):
        observe_parallel_commit_window(instance.attempt, source_context(), instance.state)
