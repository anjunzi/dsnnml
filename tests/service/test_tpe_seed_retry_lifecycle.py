"""Actual root failure through registered child recovery and delivery."""

import os

import pytest

from dsnnml.service import tpe_seed_root_execution as execution
from dsnnml.service.job_manager import JobManager
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.tpe_queue import prepare_queued_seeded_retry, transition_queued_seeded_retry
from dsnnml.service.tpe_retry_admission import register_seeded_retry
from dsnnml.service.tpe_seed_completion import load_completed_seeded_run
from dsnnml.service.tpe_seed_retry_lifecycle import execute_seeded_retry_lifecycle
from dsnnml.service.tpe_seed_root_failure import close_seeded_root_training_failure
from tests.service import test_tpe_seed_root_execution as fixtures
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_seed_root_retry_bridge import _partial_actual_root

STAGES = (
    "reserve_seeded_retry", "prepare_seeded_retry", "execute_owned_seeded_retry",
    "reserve_seeded_delivery", "execute_owned_seeded_export", "execute_owned_seeded_publication",
    "complete_seeded_run",
)


@pytest.mark.skipif(os.name != "nt", reason="Actual owned Windows CPU child failure lifecycle")
@pytest.mark.parametrize("mode", ["failed", "canceled", "corrupt_stop", "crashed"])
def test_lifecycle_closes_only_proven_training_outcome(tmp_path, monkeypatch, mode):
    from dsnnml.domain.cancellation import CancellationRequested
    from dsnnml.service import tpe_seed_retry_lifecycle as lifecycle
    from tests.service.test_tpe_seed_authority import owned
    from tests.service.test_tpe_seed_retry_failure import _cancel_worker
    from tests.service.test_tpe_seed_retry_plan import _partial_seed_worker
    from tests.service.test_tpe_supervision import _crashed

    repository = owned(tmp_path, real=True, worker=_partial_seed_worker,
                       max_reserved_epochs=8 if mode in {"failed", "corrupt_stop"} else 12)
    source, files = repository.get_run_with_order("run"), _files(tmp_path / "run")
    original, errors = lifecycle.execute_owned_seeded_retry, []

    def observe_error(*args, **kwargs):
        try:
            return original(*args, **kwargs)
        except Exception as error:
            errors.append(error)
            if mode == "corrupt_stop":
                (tmp_path / "child/seeded-tpe-retry-exit.json").write_text("{}")
            raise

    monkeypatch.setattr(lifecycle, "execute_owned_seeded_retry", observe_error)
    monkeypatch.setattr(lifecycle, "reserve_seeded_delivery", lambda *a, **k: pytest.fail("failed training delivered"))
    if mode in {"canceled", "crashed"}:
        monkeypatch.setattr("dsnnml.service.tpe_seed_dispatch._seeded_retry_worker",
                            _cancel_worker if mode == "canceled" else _crashed)
    with pytest.raises((NodeExecutionError, CancellationRequested)) as caught:
        lifecycle.execute_seeded_retry_lifecycle(repository, tmp_path, "run", "child")
    assert len(errors) == 1 and caught.value is errors[0]
    run = repository.get_run("child")
    if mode in {"failed", "canceled", "crashed"}:
        assert run["status"] == ("failed" if mode == "crashed" else mode)
        assert caught.value.seeded_retry_closed_run == run
        assert not hasattr(caught.value, "seeded_retry_close_error")
    else:
        assert run["status"] == "running" and caught.value.seeded_retry_close_error
        assert not hasattr(caught.value, "seeded_retry_closed_run")
    assert not list((tmp_path / "child").rglob("*.onnx"))
    assert repository.get_run_with_order("run") == source and _files(tmp_path / "run") == files


@pytest.mark.parametrize("failed_stage", STAGES)
def test_orchestration_preserves_stage_error_without_followup_or_status_write(tmp_path, monkeypatch, failed_stage):
    # Control-flow only: no claim that these stubbed phases prove recoverability.
    from dsnnml.service import tpe_seed_retry_lifecycle as lifecycle
    from tests.service.test_tpe_seed_queue import pending_child

    repository, root = pending_child(tmp_path)
    transition_queued_seeded_retry(repository, tmp_path, root.name, start=True)
    before, files = repository.get_run(root.name), _files(root)
    calls, error = [], RuntimeError("phase-owned original failure")

    def stage(name):
        def run(*args, **kwargs):
            calls.append(name)
            if name == failed_stage:
                raise error
        return run

    for name in STAGES:
        monkeypatch.setattr(lifecycle, name, stage(name))
    with pytest.raises(RuntimeError) as caught:
        lifecycle.execute_seeded_retry_lifecycle(repository, tmp_path, "run", root.name)
    assert caught.value is error
    assert calls == list(STAGES[:STAGES.index(failed_stage) + 1])
    assert repository.get_run(root.name) == before and _files(root) == files


@pytest.mark.skipif(os.name != "nt", reason="Actual owned Windows minimal CPU lifecycle")
def test_registered_child_resumes_delivers_and_rejects_reexecution(tmp_path, monkeypatch):
    original = fixtures.order_fixture

    def budget(path):
        order = original(path)
        hpo = order["recipe_snapshot"]["nodes"][0]["parameters"]["hpo"]
        hpo.update(max_reserved_epochs=12, timeout_seconds=600)
        return order

    monkeypatch.setattr(fixtures, "order_fixture", budget)
    manager = JobManager(tmp_path)
    try:
        repository = fixtures.registered_root(tmp_path)
        monkeypatch.setattr(execution, "_seeded_root_worker", _partial_actual_root)
        with pytest.raises(NodeExecutionError, match="actual root partial seed failure"):
            execution.execute_owned_seeded_root(repository, tmp_path, "run")
        close_seeded_root_training_failure(repository, tmp_path, "run", error="actual root failure")
        source, files = repository.get_run_with_order("run"), _files(tmp_path / "run")
        child, replayed = register_seeded_retry(manager, "run", idempotency_key="lifecycle", allowed_roots=[tmp_path])
        assert not replayed
        child_id = child["job_id"]
        prepare_queued_seeded_retry(repository, tmp_path, child_id)
        assert transition_queued_seeded_retry(repository, tmp_path, child_id, start=True)["dispatch_authorized"]
        final, reused = execute_seeded_retry_lifecycle(repository, tmp_path, "run", child_id)
        assert not reused and final["status"] == "succeeded"
        loaded = load_completed_seeded_run(repository, tmp_path, child_id)
        assert loaded["run"] == final
        assert loaded["evidence"]["reserved_epochs"] == 9
        completed = _files(tmp_path / child_id)
        with pytest.raises(ValueError):
            execute_seeded_retry_lifecycle(repository, tmp_path, "run", child_id)
        assert _files(tmp_path / child_id) == completed and repository.get_run(child_id) == final
        assert repository.get_run_with_order("run") == source and _files(tmp_path / "run") == files
        assert not manager._futures
    finally:
        manager.shutdown()
