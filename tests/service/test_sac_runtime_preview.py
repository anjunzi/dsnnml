"""Runtime import/identity checks only: no SAC fits or device discovery."""

from types import SimpleNamespace

import pytest

from dsnnml.service.sac_runtime_preview import (
    probe_sac_spawn_runtime,
    supports_sac_spawn_preview,
    validate_sac_runtime,
)


def test_real_spawn_runtime_observation_does_not_force_one_thread():
    current = probe_sac_spawn_runtime()
    validate_sac_runtime(current, current)
    assert current["device"] == "cpu" and current["torch_threads"] >= 1


def test_runtime_probe_busy_is_fail_closed():
    from dsnnml.service import sac_runtime_preview

    assert sac_runtime_preview._SLOT.acquire(blocking=False)
    try:
        with pytest.raises(ValueError, match="busy"):
            probe_sac_spawn_runtime()
    finally:
        sac_runtime_preview._SLOT.release()


@pytest.mark.parametrize("key,value", [("device", "cuda"), ("torch_version", "other"),
    ("numpy_version", "other"), ("torch_threads", 1), ("torch_threads", True),
    ("torch_threads", 0), ("extra", 1)])
def test_exact_runtime_identity_required(key, value):
    parent = dict(device="cpu", torch_version="2.4.1", numpy_version="1.24.4", torch_threads=8)
    with pytest.raises(ValueError):
        validate_sac_runtime(parent, {**parent, key: value})


def test_runtime_support_is_conservative():
    from dsnnml.service.node_executor_policy import NodeExecutorPolicy
    from dsnnml.service.node_runner import NodeRunnerRegistry
    from dsnnml.service.runner import DefaultJobRunner

    manager = SimpleNamespace(_runner=DefaultJobRunner(), _execution_mode="thread")
    assert supports_sac_spawn_preview(manager)
    manager._execution_mode = "process"
    assert not supports_sac_spawn_preview(manager)
    manager._execution_mode = "thread"
    manager._runner = DefaultJobRunner(node_runners=NodeRunnerRegistry())
    assert not supports_sac_spawn_preview(manager)
    manager._runner = DefaultJobRunner(executor_policy=NodeExecutorPolicy(node_overrides={"agent": "inline"}))
    assert not supports_sac_spawn_preview(manager)


def test_report_marks_runtime_mismatch_without_admission(tmp_path, monkeypatch):
    from dsnnml.service import sac_candidate_api

    runtime = dict(device="cpu", torch_version="2.4.1", numpy_version="1.24.4", torch_threads=8)
    result = dict(artifact_sha256={}, environment_sha256="env", selected_content_sha256="weights",
        control_semantics_sha256="semantics", candidate={"candidate_environment_sha256": "new"}, parent_runtime=runtime,
        execution_fingerprint="fp")
    monkeypatch.setattr(sac_candidate_api, "sac_parent_preview", lambda *a, **k: result)
    repository = SimpleNamespace(get_run_with_order=lambda job: {})
    report = sac_candidate_api.candidate_report(repository, tmp_path, "parent", {},
        runtime_probe=lambda: {**runtime, "torch_threads": 1})
    assert not report["eligible"] and report["submission_status"] == "not_available"
    assert report["issues"][0]["code"] == "SAC_CANDIDATE_RUNTIME_MISMATCH"
    monkeypatch.setattr("dsnnml.service.sac_parent_authority.inspect_sac_parent_files",
                        lambda *a, **k: {"artifact_sha256": {}, "execution_fingerprint": "fp"})
    report = sac_candidate_api.candidate_report(repository, tmp_path, "parent", {}, runtime_probe=lambda: runtime)
    assert report["eligible"] and report["submission_status"] == "not_available"
    assert "sac_spawn_startup_runtime" in report["checked"]
    assert "sac_execution_runtime_recheck" in report["pending_checks"]
