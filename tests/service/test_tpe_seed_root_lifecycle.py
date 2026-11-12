"""Actual root orchestration; no public or JobManager admission claimed."""

import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_seed_root_execution as execution
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_seed_root_lifecycle import execute_seeded_root_lifecycle
from tests.service import test_tpe_seed_root_execution as fixtures
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_root_cancellation_close import _cancel_actual_root
from tests.service.test_tpe_seed_root_interruption_close import _exit_before_training
from tests.service.test_tpe_seed_root_retry_bridge import _partial_actual_root


@pytest.mark.parametrize("failed_stage", ["reserve", "export", "publish", "finalize"])
def test_later_stage_exception_never_uses_training_closure(tmp_path, monkeypatch, failed_stage):
    from dsnnml.service import tpe_seed_root_lifecycle as lifecycle

    repository = fixtures.registered_root(tmp_path)
    calls, error = [], RuntimeError("later stage failure")
    stages = [("train", "execute_owned_seeded_root"), ("reserve", "reserve_seeded_root_delivery"),
              ("export", "execute_owned_root_export"), ("publish", "execute_owned_root_publication"),
              ("finalize", "complete_seeded_root_run")]
    def stage(name):
        def invoke(*args, **kwargs):
            calls.append(name)
            if name == failed_stage:
                raise error
        return invoke
    for name, function in stages:
        monkeypatch.setattr(lifecycle, function, stage(name))
    for name in ("failure", "cancellation", "interruption"):
        monkeypatch.setattr(lifecycle, "close_seeded_root_training_" + name,
                            lambda *a, **k: pytest.fail("later stage used training closure"))
    before, files = repository.get_run("run"), _files(tmp_path / "run")
    with pytest.raises(RuntimeError) as caught:
        lifecycle.execute_seeded_root_lifecycle(repository, tmp_path, "run")
    assert caught.value is error
    names = [name for name, _ in stages]
    assert calls == names[:names.index(failed_stage) + 1]
    assert repository.get_run("run") == before and _files(tmp_path / "run") == files


def test_precancel_never_starts_or_invents_a_stopped_run(tmp_path):
    repository = fixtures.registered_root(tmp_path)
    token = CancellationToken()
    token.request("stop before dispatch")
    before, files = repository.get_run("run"), _files(tmp_path / "run")
    with pytest.raises(CancellationRequested, match="stop before dispatch"):
        execute_seeded_root_lifecycle(repository, tmp_path, "run", cancellation_token=token)
    assert repository.get_run("run") == before and _files(tmp_path / "run") == files


@pytest.mark.skipif(os.name != "nt", reason="Actual Windows owned root lifecycle")
@pytest.mark.parametrize("mode", ["failed", "canceled", "interrupted", "missing_stop", "success"])
def test_single_root_lifecycle_closes_only_proven_outcomes(tmp_path, monkeypatch, mode):
    original = fixtures.order_fixture

    def order(path):
        value = original(path)
        value["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]["timeout_seconds"] = 300
        return value

    monkeypatch.setattr(fixtures, "order_fixture", order)
    repository = fixtures.registered_root(tmp_path)
    root = tmp_path / "run"
    if mode == "success":
        final, reused = execute_seeded_root_lifecycle(repository, tmp_path, "run")
        assert final["status"] == "succeeded" and not reused
        assert (root / "onnx/blackbox_step.onnx").is_file()
    else:
        worker = {"failed": _partial_actual_root, "canceled": _cancel_actual_root,
                  "interrupted": _exit_before_training, "missing_stop": _partial_actual_root}[mode]
        monkeypatch.setattr(execution, "_seeded_root_worker", worker)
        if mode == "missing_stop":
            def no_receipt(self, stopped):
                raise OSError("receipt persistence unavailable")
            monkeypatch.setattr(execution._RegisteredSeedRoot, "record", no_receipt)
        with pytest.raises((NodeExecutionError, CancellationRequested)) as caught:
            execute_seeded_root_lifecycle(repository, tmp_path, "run")
        final = repository.get_run("run")
        if mode == "missing_stop":
            assert final["status"] == "running"
            assert hasattr(caught.value, "seeded_root_close_error")
            assert not hasattr(caught.value, "seeded_root_closed_run")
        else:
            assert final["status"] == ("canceled" if mode == "canceled" else "failed")
            assert caught.value.seeded_root_closed_run == final
            assert not hasattr(caught.value, "seeded_root_close_error")
        assert not list(root.rglob("*.onnx"))
    files = _files(root)
    with pytest.raises(ValueError):
        execute_seeded_root_lifecycle(repository, tmp_path, "run")
    assert repository.get_run("run") == final and _files(root) == files
