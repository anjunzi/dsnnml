"""Dependency readiness is checked before the owned queue start, never training."""

import importlib
from types import SimpleNamespace

import pytest

from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service import tpe_manager
from dsnnml.service.job_manager import JobManager
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_queue import _pending


@pytest.mark.parametrize("fault", ["none", "missing", "dll", "version", "provider", "runner", "mode", "platform"])
def test_runtime_gate_requires_dependencies_without_creating_work(tmp_path, monkeypatch, fault):
    manager = JobManager(tmp_path)
    try:
        repo, root = _pending(tmp_path)
        before, files = repo.get_run(root.name), _files(root)
        calls = []

        def load(name):
            calls.append(name)
            if name == "onnx" and fault in ("missing", "dll"):
                raise (ImportError("missing") if fault == "missing" else OSError("DLL unavailable"))
            version = "4.4.0" if fault == "version" else "4.5.0"
            return SimpleNamespace(__version__=version,
                get_available_providers=lambda: [] if fault == "provider" else ["CPUExecutionProvider"])

        monkeypatch.setattr(importlib, "import_module", load)
        monkeypatch.setattr(tpe_manager, "os", SimpleNamespace(name="posix" if fault == "platform" else "nt"))
        if fault == "runner":
            manager._runner = lambda context: None
        if fault == "mode":
            manager._execution_mode = "process"
        if fault == "none":
            versions = tpe_manager.require_tpe_runtime(manager)
            assert versions["optuna"] == "4.5.0"
            assert calls == ["optuna", "torch", "numpy", "onnx", "onnxruntime"]
        else:
            with pytest.raises(ValueError):
                tpe_manager.require_tpe_runtime(manager)
        assert repo.get_run(root.name) == before and _files(root) == files
    finally:
        manager.shutdown()


def test_runtime_failure_keeps_queued_authority_and_never_dispatches(tmp_path, monkeypatch):
    manager = JobManager(tmp_path)
    try:
        repo, root = _pending(tmp_path)
        before, files = repo.get_run(root.name), _files(root)

        def reject(*args):
            raise ValueError("runtime unavailable")

        monkeypatch.setattr(tpe_manager, "require_tpe_runtime", reject)
        monkeypatch.setattr(tpe_manager, "transition_queued_tpe_run", lambda *a, **k: pytest.fail("started queue"))
        monkeypatch.setattr(tpe_manager, "execute_tpe_lifecycle", lambda *a, **k: pytest.fail("dispatched"))
        tpe_manager.execute_owned(manager, root.name, CancellationToken())
        assert repo.get_run(root.name) == manager.get(root.name) == before
        assert _files(root) == files
        assert not manager._futures and not manager._cancel_tokens
    finally:
        manager.shutdown()
