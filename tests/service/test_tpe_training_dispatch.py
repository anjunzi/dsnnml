"""Owned minimal CPU orchestration; public admission and delivery stay closed."""

import json
import os

import pytest

from dsnnml.domain.cancellation import CancellationRequested, CancellationToken
from dsnnml.service import tpe_training_dispatch as dispatch
from dsnnml.service.node_runner import (
    FunctionNodeRunner,
    NodeExecutionError,
    NodeExecutionRequest,
    NodeRunnerRegistry,
)
from dsnnml.service.node_worker import NodeProcessExecutor
from dsnnml.service.tpe_order_contract import prepare_tpe_order
from dsnnml.service.tpe_supervision import TPEStopRecorder
from tests.service.test_cnn_progress_inspection import _files
from tests.service.test_tpe_retry_registration import child
from tests.service.test_tpe_root_dispatch import _setup
from tests.service.test_tpe_supervision import _partial_tpe_failure


def _source_and_retry(tmp_path):
    repo, source_root = _setup(tmp_path)
    order = repo.get_run_with_order("run")["order"]
    context = prepare_tpe_order(order, source_root, "run")["context"]
    request = NodeExecutionRequest(f"run:{context.stage_id}:{context.node_id}", context.envelope, context.runtime)
    owner = TPEStopRecorder(request, order)
    registry = NodeRunnerRegistry()
    registry.register(FunctionNodeRunner("CNNFieldEncoder", _partial_tpe_failure))
    with pytest.raises(NodeExecutionError, match="partial TPE failure"):
        NodeProcessExecutor(timeout_seconds=30, require_parent_death_containment=True).execute(
            registry, request, before_process_start=owner.arm, on_process_stopped=owner.record)
    from dsnnml.service.tpe_failure_completion import close_root_training_failure

    closed, reused = close_root_training_failure(repo, tmp_path, "run", error="owned root training failure")
    assert not reused and closed["status"] == "failed"
    assert close_root_training_failure(repo, tmp_path, "run", error="owned root training failure") == (closed, True)
    source = repo.get_run_with_order("run")
    proposal = child(source, "training-dispatch")
    repo.reserve_retry(source=source, initial_run=proposal)
    repo.upsert_run({**proposal, "status": "running"})
    root = tmp_path / proposal["job_id"]
    root.mkdir()
    (root / "order.json").write_text(json.dumps(order))
    (root / "status.json").write_text(json.dumps(repo.get_run(root.name)))
    return repo, source_root, root


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("fault", [None, "cancel_after_verification", "preparation_failed"])
def test_real_training_dispatch(tmp_path, monkeypatch, fault):
    repo, source_root, root = _source_and_retry(tmp_path)
    source, source_files = repo.get_run_with_order("run"), _files(source_root)
    token = CancellationToken()
    if fault == "cancel_after_verification":
        original = dispatch.seal_retry_verification_success

        def seal(*args, **kwargs):
            result = original(*args, **kwargs)
            token.request("stop after sealed verification")
            return result

        monkeypatch.setattr(dispatch, "seal_retry_verification_success", seal)
        with pytest.raises(CancellationRequested) as raised:
            dispatch.execute_training_retry(repo, tmp_path, root.name, cancellation_token=token)
        assert not hasattr(raised.value, "tpe_settlement_error")
        run = repo.get_run(root.name)
        assert set(run["tpe_retry_preparation_success"]) == {"verification"}
        assert "tpe_retry_preparation_settlement" not in run
        assert not (root / "tpe-retry-preparation-exit.json").exists()
    elif fault == "preparation_failed":
        from tests.service.test_tpe_retry_preparation_supervision import _preparation_failed

        monkeypatch.setattr(dispatch, "_preparation_worker", _preparation_failed)
        with pytest.raises(NodeExecutionError) as raised:
            dispatch.execute_training_retry(repo, tmp_path, root.name)
        assert not hasattr(raised.value, "tpe_settlement_error")
        run = repo.get_run(root.name)
        bill = run["tpe_retry_preparation_settlement"]
        assert bill["stage"] == "preparation" and bill["phase"] == "failed"
        assert bill["settlement_performed"] and not bill["recovery_authorized"]
        assert bill["charged_seconds"] > run["tpe_retry_preparation_success"]["verification"]["report"]["charged_seconds"]
    else:
        output = dispatch.execute_training_retry(repo, tmp_path, root.name)
        run = repo.get_run(root.name)
        bill = output["training_settlement"]
        assert bill == run["tpe_supervised_settlement"]
        assert bill["phase"] == "trials_completed" and bill["settlement_performed"]
        assert not output["delivery_performed"] and not output["run_closed"]
        seals = run["tpe_retry_preparation_success"]
        assert set(seals) == {"verification", "preparation"}
        assert 0 < seals["verification"]["report"]["charged_seconds"] < seals["preparation"]["report"]["charged_seconds"] < bill["charged_seconds"]
        assert bill["remaining_seconds"] < seals["preparation"]["report"]["remaining_seconds"]
    assert run["status"] == "running" and not list(root.rglob("*.onnx"))
    assert repo.get_run_with_order("run") == source and _files(source_root) == source_files
    snapshot = _files(root)
    with pytest.raises(ValueError, match="relaunch"):
        dispatch.execute_training_retry(repo, tmp_path, root.name)
    assert repo.get_run(root.name) == run and _files(root) == snapshot
    if fault == "preparation_failed":
        _assert_failure_proposal(repo, root, "preparation")


def _assert_failure_proposal(repo, root, stage):
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from dsnnml.service.tpe_failure import inspect_training_retry_failure

    before, files = repo.get_run(root.name), _files(root)
    result = inspect_training_retry_failure(ReadOnlyRunRepository(repo.db_path), root.parent, root.name)
    assert result["stage"] == stage and not result["closure_authorized"] and not result["recovery_authorized"]
    assert not result["writes_performed"]
    assert repo.get_run(root.name) == before and _files(root) == files
    from dsnnml.service.tpe_failure import inspect_closed_training_retry_failure
    from dsnnml.service.tpe_failure_completion import close_training_retry_failure

    if stage == "training":
        from unittest.mock import patch

        from dsnnml.service import tpe_failure_completion

        publish = tpe_failure_completion._publish

        def interrupted(path, value):
            if path.name == "run.json":
                raise OSError("owned failure snapshot interruption")
            return publish(path, value)

        with patch.object(tpe_failure_completion, "_publish", interrupted):
            with pytest.raises(OSError, match="snapshot interruption"):
                close_training_retry_failure(repo, root.parent, root.name, error="owned minimal CPU failure")
        assert repo.get_run(root.name) == before
    final, reused = close_training_retry_failure(repo, root.parent, root.name, error="owned minimal CPU failure")
    assert reused == (stage == "training") and final["status"] == "failed"
    closed_files = _files(root)
    closed = inspect_closed_training_retry_failure(ReadOnlyRunRepository(repo.db_path), root.parent, root.name)
    assert closed["bill_sha256"] == result["bill_sha256"] and closed["charged_seconds"] == result["charged_seconds"]
    assert close_training_retry_failure(repo, root.parent, root.name, error="owned minimal CPU failure") == (final, True)
    assert _files(root) == closed_files


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
@pytest.mark.parametrize("fault", ["preclaim", "failed", "crashed", "uncommitted"])
def test_real_training_failure_is_billed_before_outer_close(tmp_path, monkeypatch, fault):
    from tests.service.test_tpe_retry_preparation_supervision import _preclaim_failed
    from tests.service.test_tpe_supervision import (
        _retry_worker_commit_crashed,
        _retry_worker_crashed,
        _retry_worker_failed,
    )

    workers = {"preclaim": _preclaim_failed, "failed": _retry_worker_failed,
               "crashed": _retry_worker_crashed, "uncommitted": _retry_worker_commit_crashed}
    phases = {"preclaim": "preclaim_stopped", "failed": "failed", "crashed": "interrupted",
              "uncommitted": "commit_uncertain"}
    repo, source_root, root = _source_and_retry(tmp_path)
    source, snapshot = repo.get_run_with_order("run"), _files(source_root)
    monkeypatch.setattr(dispatch, "_training_worker", workers[fault])
    with pytest.raises(NodeExecutionError) as raised:
        dispatch.execute_training_retry(repo, tmp_path, root.name)
    assert not hasattr(raised.value, "tpe_settlement_error")
    run = repo.get_run(root.name)
    bill = run["tpe_supervised_settlement"]
    assert bill["phase"] == phases[fault] and bill["settlement_performed"]
    assert bill["charged_seconds"] > run["tpe_retry_preparation_success"]["preparation"]["report"]["charged_seconds"]
    assert run["status"] == "running" and not list(root.rglob("*.onnx"))
    assert repo.get_run_with_order("run") == source and _files(source_root) == snapshot
    _assert_failure_proposal(repo, root, "training")


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
def test_real_canceled_training_closes_without_failed_retry(tmp_path, monkeypatch):
    from dsnnml.service.order_repository import ReadOnlyRunRepository
    from dsnnml.service.tpe_failure import (
        inspect_closed_training_retry_cancellation,
        inspect_training_retry_cancellation,
    )
    from dsnnml.service.tpe_failure_completion import (
        close_training_retry_cancellation,
        close_training_retry_failure,
    )
    from tests.service.test_tpe_supervision import _retry_worker_canceled

    repo, source_root, root = _source_and_retry(tmp_path)
    source, source_files = repo.get_run_with_order("run"), _files(source_root)
    monkeypatch.setattr(dispatch, "_training_worker", _retry_worker_canceled)
    with pytest.raises(CancellationRequested) as raised:
        dispatch.execute_training_retry(repo, tmp_path, root.name)
    assert not hasattr(raised.value, "tpe_settlement_error")
    reader = ReadOnlyRunRepository(repo.db_path)
    proof = inspect_training_retry_cancellation(reader, tmp_path, root.name)
    assert proof["phase"] == "canceled" and not proof["recovery_authorized"]
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError):
        close_training_retry_failure(repo, tmp_path, root.name, error="not failure")
    assert repo.get_run(root.name) == before and _files(root) == files
    final, reused = close_training_retry_cancellation(repo, tmp_path, root.name, reason="owned training cancellation")
    assert final["status"] == "canceled" and not reused
    closed = inspect_closed_training_retry_cancellation(reader, tmp_path, root.name)
    assert closed["bill_sha256"] == proof["bill_sha256"] and closed["charged_seconds"] == proof["charged_seconds"]
    files = _files(root)
    assert close_training_retry_cancellation(repo, tmp_path, root.name, reason="owned training cancellation") == (final, True)
    canceled = repo.get_run_with_order(root.name)
    with pytest.raises(ValueError):
        repo.reserve_retry(source=canceled, initial_run=child(canceled, "forbidden-retry"))
    assert repo.get_run(root.name) == final and _files(root) == files
    assert repo.get_run_with_order("run") == source and _files(source_root) == source_files
    assert not list(root.rglob("*.onnx"))


@pytest.mark.skipif(os.name != "nt", reason="Windows owned process supervision")
def test_real_completed_training_can_reserve_delivery_once(tmp_path):
    from dsnnml.service.tpe_delivery_reservation import reserve_tpe_delivery

    repo, source_root, root = _source_and_retry(tmp_path)
    source, snapshot = repo.get_run_with_order("run"), _files(source_root)
    training = dispatch.execute_training_retry(repo, tmp_path, root.name)["training_settlement"]
    reserved = reserve_tpe_delivery(repo, tmp_path, root.name)
    assert reserved["phase"] == "reserved" and not reserved["delivery_authorized"]
    assert reserved["charged_seconds"] > training["charged_seconds"]
    assert reserved["remaining_seconds"] < training["remaining_seconds"]
    assert repo.get_run(root.name)["status"] == "running" and not list(root.rglob("*.onnx"))
    assert repo.get_run_with_order("run") == source and _files(source_root) == snapshot
    before, files = repo.get_run(root.name), _files(root)
    with pytest.raises(ValueError, match="already consumed"):
        reserve_tpe_delivery(repo, tmp_path, root.name)
    assert repo.get_run(root.name) == before and _files(root) == files
