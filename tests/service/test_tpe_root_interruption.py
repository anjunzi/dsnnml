"""A real hard exit can close without fabricating a terminal or recovery proof."""

import os

import pytest

from dsnnml.service import tpe_root_dispatch as dispatch
from dsnnml.service.node_runner import NodeExecutionError
from dsnnml.service.order_repository import ReadOnlyRunRepository
from dsnnml.service.tpe_failure import inspect_closed_root_training_interruption
from dsnnml.service.tpe_failure_completion import close_root_training_interruption
from dsnnml.service.tpe_journal import _bytes
from dsnnml.service.tpe_retry_plan import plan_tpe_retry
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_root_dispatch import _setup


def _crash_before_training(context):
    from dsnnml.service import cnn_execution

    def stop(*args, **kwargs):
        os._exit(91)

    cnn_execution.execute_cnn_field = stop
    return dispatch._search_worker(context)


def _crash_before_terminal(context):
    from dsnnml.service import tpe_cnn_execution

    publish = tpe_cnn_execution._publish

    def stop(path, value):
        if path.name == "attempt-terminal.json":
            os._exit(92)
        return publish(path, value)

    tpe_cnn_execution._publish = stop
    return dispatch._search_worker(context)


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("worker", [_crash_before_training, _crash_before_terminal])
def test_real_root_hard_exit_closes_but_does_not_authorize_retry(tmp_path, worker):
    repo, root = _setup(tmp_path)
    # Keep the original callable so the injected worker does not recurse.
    from dsnnml.service.node_runner import (
        FunctionNodeRunner,
        NodeExecutionRequest,
        NodeRunnerRegistry,
    )
    from dsnnml.service.node_worker import NodeProcessExecutor
    from dsnnml.service.tpe_order_contract import prepare_tpe_order
    from dsnnml.service.tpe_supervision import TPEStopRecorder

    order = repo.get_run_with_order(root.name)["order"]
    context = prepare_tpe_order(order, root, root.name)["context"]
    request = NodeExecutionRequest(f"{root.name}:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = TPEStopRecorder(request, order)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", worker))
    with pytest.raises(NodeExecutionError):
        NodeProcessExecutor(timeout_seconds=60, require_parent_death_containment=True).execute(
            registry, request, before_process_start=owner.arm, on_process_stopped=owner.record)
    assert not (root / "tpe/attempt-terminal.json").exists()
    evidence = _files(root / "tpe")
    final, reused = close_root_training_interruption(repo, tmp_path, root.name, error="owned hard exit")
    assert final["status"] == "failed" and not reused
    proof = inspect_closed_root_training_interruption(ReadOnlyRunRepository(repo.db_path), tmp_path, root.name)
    assert proof["phase"] == "interrupted" and proof["charged_seconds"] > 0
    assert proof["reserved_epochs"] == 2 and not proof["recovery_authorized"]
    assert close_root_training_interruption(repo, tmp_path, root.name, error="owned hard exit") == (final, True)
    assert _files(root / "tpe") == evidence
    source = repo.get_run_with_order(root.name)
    proposal = child(source, "not-approved")
    repo.reserve_retry(source=source, initial_run=proposal)
    repo.upsert_run({**proposal, "status": "running"})
    child_root = tmp_path / proposal["job_id"]
    child_root.mkdir()
    (child_root / "order.json").write_bytes(_bytes(order))
    (child_root / "status.json").write_bytes(_bytes(repo.get_run(proposal["job_id"])))
    with pytest.raises(ValueError, match="evidence"):
        plan_tpe_retry(repo, tmp_path, root.name, proposal["job_id"])
    # Even malformed terminal bytes cannot be reclassified as missing.
    (root / "tpe/attempt-terminal.json").write_text("{}")
    files = _files(root)
    with pytest.raises(ValueError, match="must not have a terminal"):
        inspect_closed_root_training_interruption(repo, tmp_path, root.name)
    assert _files(root) == files and repo.get_run(root.name) == final
