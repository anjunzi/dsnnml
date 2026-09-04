from __future__ import annotations

import hashlib
from dataclasses import replace

import pytest

from dsnnml.service.node_runner import (
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeRuntimeResources,
)
from dsnnml.service.remote_execution_client import RemoteClaim
from dsnnml.service.remote_execution_protocol import (
    RemoteNodeCancelRequest,
    RemoteNodeError,
    RemoteNodeState,
    RemoteNodeStatus,
    RemoteNodeTask,
)
from dsnnml.service.remote_worker_repository import (
    RemoteWorkerReceiptRepository,
    RemoteWorkerRepositoryConflictError,
)

NOW = "2026-08-06T08:00:00+08:00"


def _task() -> RemoteNodeTask:
    request = NodeExecutionRequest(
        request_id="run-1:stage-1:probe",
        envelope=NodeExecutionEnvelope(
            graph_id="graph-1",
            component="Probe",
            node_id="probe",
            stage_id="stage-1",
        ),
        runtime=NodeRuntimeResources(
            run_id="run-1",
            workspace_uri="https://objects.example/workspaces/run-1/probe",
        ),
    )
    return RemoteNodeTask(
        execution_id=request.request_id,
        idempotency_key="run-1:stage-1:probe:attempt-1",
        attempt=1,
        request=request,
        output_base_uri="https://objects.example/outputs/run-1",
        created_at=NOW,
        timeout_seconds=30,
        lease_seconds=10,
    )


def _claim(task=None, *, worker_id="worker-1", fingerprint=None) -> RemoteClaim:
    selected = task or _task()
    task_fingerprint = fingerprint or hashlib.sha256(
        selected.to_json().encode("utf-8")
    ).hexdigest()
    return RemoteClaim(
        task=selected,
        task_fingerprint=task_fingerprint,
        assigned_worker_id=worker_id,
        claim_expires_at="2026-08-06T08:00:10+08:00",
        server_time=NOW,
        request_id="request-1",
    )


def _status(task, sequence, state, **kwargs):
    return RemoteNodeStatus(
        execution_id=task.execution_id,
        idempotency_key=task.idempotency_key,
        attempt=task.attempt,
        sequence=sequence,
        state=state,
        occurred_at=NOW,
        worker_id="worker-1",
        lease_expires_at=(
            "2026-08-06T08:00:10+08:00"
            if state in {RemoteNodeState.RUNNING, RemoteNodeState.CANCELING}
            else ""
        ),
        **kwargs,
    )


def test_claim_receipt_survives_reopen_and_state_dir_is_worker_bound(tmp_path):
    repository = RemoteWorkerReceiptRepository(tmp_path, worker_id="worker-1")
    first = repository.accept_claim(_claim())

    restored = RemoteWorkerReceiptRepository(tmp_path, worker_id="worker-1")
    second = restored.accept_claim(_claim())

    assert second == first
    assert second.last_sequence == 1
    assert second.latest_status is None
    with pytest.raises(RemoteWorkerRepositoryConflictError, match="different worker_id"):
        RemoteWorkerReceiptRepository(tmp_path, worker_id="worker-2")


def test_claim_rejects_assignment_fingerprint_and_body_collisions(tmp_path):
    repository = RemoteWorkerReceiptRepository(tmp_path, worker_id="worker-1")
    with pytest.raises(RemoteWorkerRepositoryConflictError, match="different Worker"):
        repository.accept_claim(_claim(worker_id="worker-2"))
    with pytest.raises(RemoteWorkerRepositoryConflictError, match="fingerprint"):
        repository.accept_claim(_claim(fingerprint="0" * 64))

    task = _task()
    repository.accept_claim(_claim(task))
    changed = replace(
        task,
        request=replace(
            task.request,
            envelope=replace(task.request.envelope, parameters={"epochs": 2}),
        ),
    )
    with pytest.raises(RemoteWorkerRepositoryConflictError, match="different task"):
        repository.accept_claim(_claim(changed))


def test_status_outbox_is_durable_idempotent_and_acknowledged_explicitly(tmp_path):
    task = _task()
    repository = RemoteWorkerReceiptRepository(tmp_path, worker_id="worker-1")
    repository.accept_claim(_claim(task))
    running = _status(task, 2, RemoteNodeState.RUNNING, progress=0.1)

    first = repository.stage_status(running)
    replay = repository.stage_status(RemoteNodeStatus.from_json(running.to_json()))
    reopened = RemoteWorkerReceiptRepository(tmp_path, worker_id="worker-1")

    assert first == replay
    assert reopened.pending_statuses()[0].status == running
    reopened.acknowledge_status(running, accepted_sequence=2)
    assert reopened.pending_statuses() == ()
    assert reopened.get_attempt(task.execution_id, task.attempt).last_sequence == 2


def test_status_sequence_and_body_conflicts_fail_closed(tmp_path):
    task = _task()
    repository = RemoteWorkerReceiptRepository(tmp_path, worker_id="worker-1")
    repository.accept_claim(_claim(task))
    running = _status(task, 2, RemoteNodeState.RUNNING, progress=0.1)
    repository.stage_status(running)

    with pytest.raises(RemoteWorkerRepositoryConflictError, match="different body"):
        repository.stage_status(replace(running, progress=0.2))
    with pytest.raises(RemoteWorkerRepositoryConflictError, match="must be 3"):
        repository.stage_status(
            _status(
                task,
                4,
                RemoteNodeState.FAILED,
                error=RemoteNodeError("REMOTE_EXECUTION_FAILED", "failed"),
            )
        )


def test_cancel_and_terminal_reconciliation_survive_restart(tmp_path):
    task = _task()
    repository = RemoteWorkerReceiptRepository(tmp_path, worker_id="worker-1")
    repository.accept_claim(_claim(task))
    cancel = RemoteNodeCancelRequest(
        cancel_id="cancel-1",
        execution_id=task.execution_id,
        idempotency_key=task.idempotency_key,
        attempt=task.attempt,
        reason="operator requested cancellation",
        requested_at=NOW,
    )
    repository.record_cancel(cancel)
    repository.record_cancel(cancel)

    reopened = RemoteWorkerReceiptRepository(tmp_path, worker_id="worker-1")
    assert reopened.pending_cancellations() == (cancel,)
    reopened.acknowledge_cancel(cancel.cancel_id)
    assert reopened.pending_cancellations() == ()

    terminal = _status(
        task,
        2,
        RemoteNodeState.FAILED,
        progress=0.5,
        error=RemoteNodeError("REMOTE_WORKER_RESTARTED", "worker restarted"),
    )
    reopened.stage_status(terminal)
    reopened.acknowledge_status(terminal, accepted_sequence=2)
    assert reopened.unreconciled_attempts()[0].terminal is True
    reopened.mark_reconciled(task.execution_id, task.attempt)
    assert reopened.unreconciled_attempts() == ()
