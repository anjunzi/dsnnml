from __future__ import annotations

import json
import sys
import threading
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_runner import (
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeRuntimeResources,
)
from dsnnml.service.remote_execution_protocol import (
    RemoteNodeCancelRequest,
    RemoteNodeError,
    RemoteNodeResult,
    RemoteNodeState,
    RemoteNodeStatus,
    RemoteNodeTask,
    RemoteResourceRequirements,
)
from dsnnml.service.remote_execution_repository import (
    RemoteExecutionRepository,
    RemoteRepositoryConflictError,
    RemoteWorkerAuthorizationError,
)
from dsnnml.service.remote_recovery import (
    CommandWorkerIsolationVerifier,
    RemoteLeaseReconciler,
    StaticWorkerIsolationVerifier,
    WorkerIsolationEvidence,
    load_command_isolation_verifier,
)
from dsnnml.service.remote_recovery_cli import main as recovery_main

T0 = datetime(2026, 8, 5, 1, 0, tzinfo=timezone.utc)
IDENTITY = "spiffe://dsnnml.local/worker/pool-a"


def _artifact(name: str = "input") -> ArtifactRef:
    return ArtifactRef(
        artifact_id=name,
        uri=f"s3://dsnnml-tests/run-1/{name}.npz",
        kind="dataset",
        format="application/x-npz",
        checksum="sha256:" + "a" * 64,
        version="1.0",
    )


def _request() -> NodeExecutionRequest:
    return NodeExecutionRequest(
        request_id="run-1:stage-1:pod",
        envelope=NodeExecutionEnvelope(
            graph_id="graph-1",
            component="PODReducer",
            node_id="pod",
            stage_id="stage-1",
            input_ports=("snapshots",),
            output_ports=("coefficients",),
            inputs={"snapshots": _artifact()},
            parameters={"rank": 2},
            execution_fingerprint="f" * 64,
        ),
        runtime=NodeRuntimeResources(
            run_id="run-1",
            workspace_uri="s3://dsnnml-tests/run-1/workspace.json",
            device="cpu",
            metadata={"executor": "remote"},
        ),
    )


def _task() -> RemoteNodeTask:
    return RemoteNodeTask(
        execution_id="run-1:stage-1:pod",
        idempotency_key="run-1:stage-1:pod:attempt-1",
        attempt=1,
        request=_request(),
        output_base_uri="s3://dsnnml-tests/run-1/stage-1/pod/",
        created_at=T0.isoformat(),
        timeout_seconds=600,
        lease_seconds=30,
        requirements=RemoteResourceRequirements(
            cpu_cores=2,
            memory_mb=2048,
            capabilities=("PODReducer", "python38"),
        ),
    )


def _register(
    repository: RemoteExecutionRepository,
    worker_id: str = "worker-01",
    *,
    capabilities=("PODReducer", "python38"),
    available_slots: int = 1,
    observed_at: datetime = T0,
) -> None:
    repository.register_worker(
        worker_id=worker_id,
        service_identity=IDENTITY,
        capabilities=capabilities,
        cpu_cores=4,
        memory_mb=4096,
        max_slots=1,
        available_slots=available_slots,
        observed_at=observed_at,
    )


def _claim(
    repository: RemoteExecutionRepository,
    worker_id: str = "worker-01",
    *,
    claimed_at: datetime = T0,
    claim_seconds: int = 10,
):
    return repository.claim_next(
        worker_id=worker_id,
        service_identity=IDENTITY,
        claimed_at=claimed_at,
        claim_seconds=claim_seconds,
    )


def _running(
    *,
    sequence: int = 2,
    occurred_at: datetime = T0 + timedelta(seconds=1),
    lease_expires_at: datetime = T0 + timedelta(seconds=31),
    worker_id: str = "worker-01",
) -> RemoteNodeStatus:
    return RemoteNodeStatus(
        execution_id=_task().execution_id,
        idempotency_key=_task().idempotency_key,
        attempt=1,
        sequence=sequence,
        state=RemoteNodeState.RUNNING,
        occurred_at=occurred_at.isoformat(),
        worker_id=worker_id,
        progress=0.1,
        lease_expires_at=lease_expires_at.isoformat(),
    )


def _result() -> RemoteNodeResult:
    return RemoteNodeResult(
        request_id=_task().request.request_id,
        component="PODReducer",
        node_id="pod",
        stage_id="stage-1",
        output_artifacts={
            "coefficients": ArtifactRef(
                artifact_id="coefficients",
                uri="s3://dsnnml-tests/run-1/stage-1/pod/coefficients.pt",
                kind="stage_output",
                format="application/x-pytorch",
                checksum="sha256:" + "b" * 64,
                version="1.0",
            )
        },
        metrics={"retained_energy": 0.999},
    )


def _succeeded() -> RemoteNodeStatus:
    return RemoteNodeStatus(
        execution_id=_task().execution_id,
        idempotency_key=_task().idempotency_key,
        attempt=1,
        sequence=3,
        state=RemoteNodeState.SUCCEEDED,
        occurred_at=(T0 + timedelta(seconds=2)).isoformat(),
        worker_id="worker-01",
        progress=1.0,
        result=_result(),
    )


def _cancel(cancel_id: str = "cancel-01") -> RemoteNodeCancelRequest:
    return RemoteNodeCancelRequest(
        cancel_id=cancel_id,
        execution_id=_task().execution_id,
        idempotency_key=_task().idempotency_key,
        attempt=1,
        reason="operator requested cancellation",
        requested_at=(T0 + timedelta(seconds=2)).isoformat(),
    )


def test_enqueue_is_idempotent_and_survives_repository_restart(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)

    first = repository.enqueue_task(_task(), enqueued_at=T0)
    duplicate = repository.enqueue_task(_task(), enqueued_at=T0 + timedelta(seconds=3))
    reopened = RemoteExecutionRepository(tmp_path)
    restored = reopened.get_attempt(_task().execution_id, 1)

    assert first.latest_status.state is RemoteNodeState.QUEUED
    assert duplicate == first
    assert restored == first
    assert len(reopened.list_statuses(_task().execution_id, 1)) == 1
    assert [event.event_kind for event in reopened.list_pending_outbox()] == ["status"]
    assert repository.db_path.name == "remote_control_plane.sqlite3"


def test_attempt_and_idempotency_identity_cannot_be_reused(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task(), enqueued_at=T0)

    with pytest.raises(RemoteRepositoryConflictError, match="different task"):
        repository.enqueue_task(
            replace(_task(), output_base_uri="s3://dsnnml-tests/other-output/"),
            enqueued_at=T0,
        )
    with pytest.raises(RemoteRepositoryConflictError, match="different task"):
        repository.enqueue_task(replace(_task(), attempt=2), enqueued_at=T0)


def test_worker_registration_binds_instance_to_service_identity(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    _register(repository)

    refreshed = repository.register_worker(
        worker_id="worker-01",
        service_identity=IDENTITY,
        capabilities=("PODReducer", "python38", "worker-v1"),
        cpu_cores=8,
        memory_mb=8192,
        max_slots=2,
        available_slots=2,
        observed_at=T0 + timedelta(seconds=5),
    )

    assert refreshed.available_slots == 2
    assert refreshed.capabilities[-1] == "worker-v1"
    with pytest.raises(RemoteWorkerAuthorizationError, match="different"):
        repository.register_worker(
            worker_id="worker-01",
            service_identity="spiffe://dsnnml.local/worker/another-pool",
            observed_at=T0,
        )


def test_claim_matches_resources_and_is_atomic_across_repository_instances(tmp_path):
    first_repository = RemoteExecutionRepository(tmp_path)
    second_repository = RemoteExecutionRepository(tmp_path)
    first_repository.enqueue_task(_task(), enqueued_at=T0)
    _register(first_repository, "worker-incompatible", capabilities=("python38",))
    _register(first_repository, "worker-01")
    _register(first_repository, "worker-02")

    assert _claim(first_repository, "worker-incompatible") is None
    first_claim = _claim(first_repository, "worker-01")
    second_claim = _claim(second_repository, "worker-02")

    assert first_claim is not None
    assert first_claim.assigned_worker_id == "worker-01"
    assert second_claim is None
    assert first_repository.get_worker("worker-01").available_slots == 0
    _register(
        first_repository,
        "worker-01",
        available_slots=1,
        observed_at=T0 + timedelta(seconds=1),
    )
    assert first_repository.get_worker("worker-01").available_slots == 0


def test_claim_response_replay_returns_existing_assignment_without_using_another_slot(
    tmp_path,
):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository)

    first = _claim(repository, claimed_at=T0)
    replay = _claim(repository, claimed_at=T0 + timedelta(seconds=1))

    assert first is not None
    assert replay is not None
    assert replay.task == first.task
    assert replay.claim_expires_at == first.claim_expires_at
    worker = repository.get_worker("worker-01")
    assert worker is not None
    assert worker.available_slots == 0


def test_concurrent_claim_race_has_exactly_one_winner(tmp_path):
    first_repository = RemoteExecutionRepository(tmp_path)
    second_repository = RemoteExecutionRepository(tmp_path)
    first_repository.enqueue_task(_task(), enqueued_at=T0)
    _register(first_repository, "worker-01")
    _register(first_repository, "worker-02")
    barrier = threading.Barrier(2)

    def race(repository, worker_id):
        barrier.wait()
        return _claim(repository, worker_id)

    with ThreadPoolExecutor(max_workers=2) as pool:
        futures = [
            pool.submit(race, first_repository, "worker-01"),
            pool.submit(race, second_repository, "worker-02"),
        ]
        claims = [future.result() for future in futures]

    winners = [claim for claim in claims if claim is not None]
    assert len(winners) == 1
    assert winners[0].assigned_worker_id in {"worker-01", "worker-02"}


def test_status_is_idempotent_and_same_sequence_body_conflict_is_rejected(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository)
    _claim(repository)
    running = _running()

    accepted = repository.record_worker_status(
        running,
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=1),
    )
    duplicate = repository.record_worker_status(
        running,
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=2),
    )

    assert accepted == duplicate
    assert accepted.lease_expires_at.endswith("Z")
    assert len(repository.list_statuses(_task().execution_id, 1)) == 2
    assert len(repository.list_pending_outbox()) == 2
    with pytest.raises(RemoteRepositoryConflictError, match="different body"):
        repository.record_worker_status(
            replace(running, progress=0.2),
            reporting_worker_id="worker-01",
            service_identity=IDENTITY,
            received_at=T0 + timedelta(seconds=2),
        )


@pytest.mark.parametrize("terminal", [False, True])
def test_status_replay_requires_attempt_owner_even_after_lease_or_terminal(tmp_path, terminal):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository)
    _register(repository, "worker-02")
    _claim(repository)
    running = _running()
    repository.record_worker_status(running, reporting_worker_id="worker-01",
                                    service_identity=IDENTITY,
                                    received_at=T0 + timedelta(seconds=1))
    if terminal:
        repository.record_worker_status(_succeeded(), reporting_worker_id="worker-01",
                                        service_identity=IDENTITY,
                                        received_at=T0 + timedelta(seconds=2))
    before = repository.get_attempt(_task().execution_id, 1)
    events = repository.list_statuses(_task().execution_id, 1)
    outbox = repository.list_pending_outbox()
    for body in (running, replace(running, worker_id="worker-02")):
        with pytest.raises(RemoteWorkerAuthorizationError, match="not assigned"):
            repository.record_worker_status(body, reporting_worker_id="worker-02",
                                            service_identity=IDENTITY,
                                            received_at=T0 + timedelta(seconds=60))
    replay = repository.record_worker_status(running, reporting_worker_id="worker-01",
                                           service_identity=IDENTITY,
                                           received_at=T0 + timedelta(seconds=60))
    assert replay == before
    assert repository.list_statuses(_task().execution_id, 1) == events
    assert repository.list_pending_outbox() == outbox


def test_status_rejects_wrong_worker_expired_claim_and_untrusted_lease(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository, "worker-01")
    _register(repository, "worker-02")
    _claim(repository, claim_seconds=5)

    with pytest.raises(RemoteWorkerAuthorizationError, match="not assigned"):
        repository.record_worker_status(
            replace(_running(), worker_id="worker-02"),
            reporting_worker_id="worker-02",
            service_identity=IDENTITY,
            received_at=T0 + timedelta(seconds=1),
        )
    with pytest.raises(RemoteRepositoryConflictError, match="claim expired"):
        repository.record_worker_status(
            replace(
                _running(),
                occurred_at=(T0 + timedelta(seconds=6)).isoformat(),
                lease_expires_at=(T0 + timedelta(seconds=36)).isoformat(),
            ),
            reporting_worker_id="worker-01",
            service_identity=IDENTITY,
            received_at=T0 + timedelta(seconds=6),
        )

    repository.release_expired_claims(observed_at=T0 + timedelta(seconds=6))
    _claim(repository, claimed_at=T0 + timedelta(seconds=7))
    with pytest.raises(RemoteRepositoryConflictError, match="lease exceeds"):
        repository.record_worker_status(
            replace(
                _running(),
                occurred_at=(T0 + timedelta(seconds=8)).isoformat(),
                lease_expires_at=(T0 + timedelta(minutes=5)).isoformat(),
            ),
            reporting_worker_id="worker-01",
            service_identity=IDENTITY,
            received_at=T0 + timedelta(seconds=8),
        )


def test_terminal_status_and_outbox_are_atomic_and_release_worker_slot(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository)
    _claim(repository)
    repository.record_worker_status(
        _running(),
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=1),
    )

    terminal = repository.record_worker_status(
        _succeeded(),
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=2),
    )

    assert terminal.terminal is True
    assert terminal.latest_status.result == _result()
    assert repository.get_worker("worker-01").available_slots == 1
    assert [event.payload["status"]["state"] for event in repository.list_pending_outbox()] == [
        "queued",
        "running",
        "succeeded",
    ]


def test_cancel_is_idempotent_attempt_bound_and_acknowledged_by_assigned_worker(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository)
    _claim(repository)

    assert repository.request_cancel(_cancel(), received_at=T0 + timedelta(seconds=2)) == _cancel()
    assert repository.request_cancel(_cancel(), received_at=T0 + timedelta(seconds=3)) == _cancel()
    assert repository.get_attempt(_task().execution_id, 1).pending_cancel == _cancel()
    with pytest.raises(RemoteRepositoryConflictError, match="different body"):
        repository.request_cancel(
            replace(_cancel(), reason="different reason"),
            received_at=T0 + timedelta(seconds=3),
        )

    acknowledged = repository.acknowledge_cancel(
        "cancel-01",
        worker_id="worker-01",
        service_identity=IDENTITY,
        acknowledged_at=T0 + timedelta(seconds=4),
    )

    assert acknowledged == _cancel()
    assert repository.get_attempt(_task().execution_id, 1).pending_cancel is None
    assert [event.event_kind for event in repository.list_pending_outbox()] == [
        "status",
        "cancel",
    ]


def test_terminal_attempt_rejects_new_cancellation(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository)
    _claim(repository)
    repository.record_worker_status(
        _running(),
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=1),
    )
    repository.record_worker_status(
        _succeeded(),
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=2),
    )

    with pytest.raises(RemoteRepositoryConflictError, match="terminal"):
        repository.request_cancel(_cancel(), received_at=T0 + timedelta(seconds=3))


def test_any_terminal_status_closes_pending_cancellation(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository)
    _claim(repository)
    repository.record_worker_status(
        _running(),
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=1),
    )
    repository.request_cancel(_cancel(), received_at=T0 + timedelta(seconds=1))

    terminal = repository.record_worker_status(
        _succeeded(),
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=2),
    )

    assert terminal.pending_cancel is None


def test_expired_queued_claim_can_be_released_without_requeueing_running_lease(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository, "worker-01")
    _register(repository, "worker-02")
    _claim(repository, "worker-01", claim_seconds=5)

    assert repository.release_expired_claims(observed_at=T0 + timedelta(seconds=4)) == 0
    assert repository.release_expired_claims(observed_at=T0 + timedelta(seconds=6)) == 1
    assert repository.get_worker("worker-01").available_slots == 1
    reassigned = _claim(
        repository,
        "worker-02",
        claimed_at=T0 + timedelta(seconds=7),
    )
    assert reassigned.assigned_worker_id == "worker-02"

    repository.record_worker_status(
        replace(
            _running(worker_id="worker-02"),
            occurred_at=(T0 + timedelta(seconds=8)).isoformat(),
            lease_expires_at=(T0 + timedelta(seconds=38)).isoformat(),
        ),
        reporting_worker_id="worker-02",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=8),
    )
    expired = repository.list_expired_leases(observed_at=T0 + timedelta(seconds=39))

    assert [record.assigned_worker_id for record in expired] == ["worker-02"]
    assert repository.release_expired_claims(observed_at=T0 + timedelta(seconds=39)) == 0
    assert _claim(
        repository,
        "worker-01",
        claimed_at=T0 + timedelta(seconds=39),
    ) is None


def test_restart_preserves_running_lease_cancel_and_unacknowledged_outbox(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository)
    _claim(repository)
    repository.record_worker_status(
        _running(),
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=1),
    )
    repository.request_cancel(_cancel(), received_at=T0 + timedelta(seconds=2))
    first_outbox = repository.list_pending_outbox()[0]
    repository.acknowledge_outbox(
        first_outbox.event_id,
        acknowledged_at=T0 + timedelta(seconds=3),
    )

    reopened = RemoteExecutionRepository(tmp_path)
    restored = reopened.get_attempt(_task().execution_id, 1)

    assert restored.latest_status.state is RemoteNodeState.RUNNING
    assert restored.assigned_worker_id == "worker-01"
    assert restored.pending_cancel == _cancel()
    assert [event.event_kind for event in reopened.list_pending_outbox()] == [
        "status",
        "cancel",
    ]


def test_invalid_state_progression_does_not_write_status_or_outbox(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository)
    _claim(repository)
    repository.record_worker_status(
        _running(),
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=1),
    )
    repository.record_worker_status(
        _succeeded(),
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=2),
    )
    backward = RemoteNodeStatus(
        execution_id=_task().execution_id,
        idempotency_key=_task().idempotency_key,
        attempt=1,
        sequence=4,
        state=RemoteNodeState.RUNNING,
        occurred_at=(T0 + timedelta(seconds=3)).isoformat(),
        worker_id="worker-01",
        progress=0.5,
        lease_expires_at=(T0 + timedelta(seconds=33)).isoformat(),
    )

    with pytest.raises(ValueError, match="invalid remote node state transition"):
        repository.record_worker_status(
            backward,
            reporting_worker_id="worker-01",
            service_identity=IDENTITY,
            received_at=T0 + timedelta(seconds=3),
        )

    assert len(repository.list_statuses(_task().execution_id, 1)) == 3
    assert len(repository.list_pending_outbox()) == 3


def test_failed_terminal_status_remains_protocol_safe(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository)
    _claim(repository)
    failed = RemoteNodeStatus(
        execution_id=_task().execution_id,
        idempotency_key=_task().idempotency_key,
        attempt=1,
        sequence=2,
        state=RemoteNodeState.FAILED,
        occurred_at=(T0 + timedelta(seconds=1)).isoformat(),
        worker_id="worker-01",
        progress=0.0,
        error=RemoteNodeError(
            code="REMOTE_MATERIALIZATION_FAILED",
            message="remote input could not be materialized",
            retryable=True,
            details={"phase": "download"},
        ),
    )

    record = repository.record_worker_status(
        failed,
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=1),
    )

    assert record.terminal is True
    assert record.latest_status.error.code == "REMOTE_MATERIALIZATION_FAILED"


def test_metrics_snapshot_reads_durable_worker_queue_and_lease_gauges(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository)
    _claim(repository)
    repository.record_worker_status(
        _running(),
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=1),
    )
    repository.request_cancel(_cancel(), received_at=T0 + timedelta(seconds=2))

    snapshot = repository.metrics_snapshot(
        observed_at=T0 + timedelta(seconds=40),
        worker_stale_seconds=30,
    )

    assert snapshot.workers_registered == 1
    assert snapshot.workers_online == 0
    assert snapshot.worker_slots_capacity == 1
    assert snapshot.worker_slots_available == 0
    assert snapshot.attempts_by_state == {"running": 1}
    assert snapshot.active_leases == 0
    assert snapshot.expired_leases == 1
    assert snapshot.pending_cancellations == 1
    assert snapshot.pending_outbox == 3


def test_expired_lease_requires_isolation_before_worker_lost_terminal(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository)
    _claim(repository)
    repository.record_worker_status(
        _running(),
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=1),
    )

    with pytest.raises(RemoteRepositoryConflictError, match="lease expired"):
        repository.record_worker_status(
            _succeeded(),
            reporting_worker_id="worker-01",
            service_identity=IDENTITY,
            received_at=T0 + timedelta(seconds=40),
        )
    assert repository.fail_isolated_expired_leases(
        isolated_worker_ids=("worker-other",),
        observed_at=T0 + timedelta(seconds=40),
    ) == []

    failed = repository.fail_isolated_expired_leases(
        isolated_worker_ids=("worker-01",),
        observed_at=T0 + timedelta(seconds=40),
    )

    assert len(failed) == 1
    assert failed[0].terminal is True
    assert failed[0].latest_status.state is RemoteNodeState.FAILED
    assert failed[0].latest_status.error.code == "REMOTE_WORKER_LOST"
    assert failed[0].latest_status.error.retryable is True
    assert failed[0].latest_status.error.details["isolation_confirmed"] is True
    assert repository.get_worker("worker-01").available_slots == 1
    assert repository.fail_isolated_expired_leases(
        isolated_worker_ids=("worker-01",),
        observed_at=T0 + timedelta(seconds=41),
    ) == []


def test_reconciler_requires_fresh_evidence_and_persists_audit_fields(tmp_path):
    repository = RemoteExecutionRepository(tmp_path)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository)
    _claim(repository)
    repository.record_worker_status(
        _running(),
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=1),
    )
    stale = StaticWorkerIsolationVerifier(
        {
            "worker-01": WorkerIsolationEvidence(
                worker_id="worker-01",
                method="host_fenced",
                confirmed_at=(T0 + timedelta(seconds=30)).isoformat(),
                reference="fence/stale",
            )
        }
    )

    blocked = RemoteLeaseReconciler(repository, stale).reconcile(
        observed_at=T0 + timedelta(seconds=40),
        apply=True,
    )

    assert blocked.eligible_worker_ids == ()
    assert blocked.blocked_workers[0]["reason"] == "evidence_stale"
    assert repository.get_attempt(_task().execution_id, 1).terminal is False

    fresh = StaticWorkerIsolationVerifier(
        {
            "worker-01": WorkerIsolationEvidence(
                worker_id="worker-01",
                method="orchestrator_eviction",
                confirmed_at=(T0 + timedelta(seconds=32)).isoformat(),
                reference="eviction/event-01",
            )
        }
    )
    dry_run = RemoteLeaseReconciler(repository, fresh).reconcile(
        observed_at=T0 + timedelta(seconds=40),
    )
    assert dry_run.eligible_worker_ids == ("worker-01",)
    assert dry_run.failed_attempts == ()
    assert repository.get_attempt(_task().execution_id, 1).terminal is False

    applied = RemoteLeaseReconciler(repository, fresh).reconcile(
        observed_at=T0 + timedelta(seconds=40),
        apply=True,
    )
    status = repository.get_attempt(_task().execution_id, 1).latest_status
    assert applied.failed_attempts[0]["error_code"] == "REMOTE_WORKER_LOST"
    assert status.error.details["isolation_method"] == "orchestrator_eviction"
    assert status.error.details["isolation_reference"] == "eviction/event-01"


def test_recovery_cli_defaults_to_dry_run_and_requires_apply(tmp_path, capsys):
    jobs_dir = tmp_path / "jobs"
    repository = RemoteExecutionRepository(jobs_dir)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository)
    _claim(repository)
    repository.record_worker_status(
        _running(),
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=1),
    )
    evidence = tmp_path / "isolation.json"
    evidence.write_text(
        """{
          "schema_version": "1.0",
          "observations": [{
            "worker_id": "worker-01",
            "method": "process_exit",
            "confirmed_at": "2026-08-05T01:00:32Z",
            "reference": "process/exit-01"
          }]
        }""",
        encoding="utf-8",
    )
    arguments = [
        "--jobs-dir",
        str(jobs_dir),
        "--isolation-evidence",
        str(evidence),
        "--observed-at",
        "2026-08-05T01:00:40Z",
    ]

    assert recovery_main(arguments) == 0
    dry_run = capsys.readouterr().out
    assert '"apply": false' in dry_run
    assert repository.get_attempt(_task().execution_id, 1).terminal is False

    assert recovery_main([*arguments, "--apply"]) == 0
    applied = capsys.readouterr().out
    assert '"error_code": "REMOTE_WORKER_LOST"' in applied
    assert repository.get_attempt(_task().execution_id, 1).terminal is True


def test_command_isolation_verifier_is_fail_closed(tmp_path):
    adapter = tmp_path / "adapter.py"
    adapter.write_text(
        "import json, sys\n"
        "print(json.dumps({'schema_version': '1.0', 'worker_id': sys.argv[1], "
        "'isolated': False, 'reason': 'worker still running'}))\n",
        encoding="utf-8",
    )
    verifier = CommandWorkerIsolationVerifier(
        (sys.executable, str(adapter), "{worker_id}"),
        timeout_seconds=5,
    )

    assert verifier.evidence_for("worker-01") is None

    with pytest.raises(ValueError, match=r"one \{worker_id\}"):
        CommandWorkerIsolationVerifier((sys.executable, str(adapter)))
    with pytest.raises(ValueError, match="absolute"):
        CommandWorkerIsolationVerifier(("python", "{worker_id}"))
    with pytest.raises(ValueError, match="finite numeric"):
        CommandWorkerIsolationVerifier(
            (sys.executable, str(adapter), "{worker_id}"),
            timeout_seconds=float("nan"),
        )


def test_command_isolation_verifier_rejects_untrusted_results(tmp_path):
    wrong_identity = tmp_path / "wrong_identity.py"
    wrong_identity.write_text(
        "import json\n"
        "print(json.dumps({'schema_version': '1.0', 'worker_id': 'worker-other', "
        "'isolated': True, 'method': 'host_fenced', "
        "'confirmed_at': '2026-08-05T01:00:32Z', 'reference': 'fence/42'}))\n",
        encoding="utf-8",
    )
    verifier = CommandWorkerIsolationVerifier(
        (sys.executable, str(wrong_identity), "{worker_id}"),
        timeout_seconds=5,
    )
    with pytest.raises(ValueError, match="identity mismatch"):
        verifier.evidence_for("worker-01")

    failed = CommandWorkerIsolationVerifier(
        (sys.executable, "-c", "raise SystemExit(7)", "{worker_id}"),
        timeout_seconds=5,
    )
    with pytest.raises(RuntimeError, match="status 7"):
        failed.evidence_for("worker-01")

    timed_out = CommandWorkerIsolationVerifier(
        (
            sys.executable,
            "-c",
            "import time; time.sleep(1)",
            "{worker_id}",
        ),
        timeout_seconds=0.01,
    )
    with pytest.raises(RuntimeError, match="timed out"):
        timed_out.evidence_for("worker-01")


def test_recovery_cli_uses_deployment_isolation_adapter(tmp_path, capsys):
    jobs_dir = tmp_path / "jobs"
    repository = RemoteExecutionRepository(jobs_dir)
    repository.enqueue_task(_task(), enqueued_at=T0)
    _register(repository)
    _claim(repository)
    repository.record_worker_status(
        _running(),
        reporting_worker_id="worker-01",
        service_identity=IDENTITY,
        received_at=T0 + timedelta(seconds=1),
    )
    adapter = tmp_path / "adapter.py"
    adapter.write_text(
        "import json, sys\n"
        "print(json.dumps({'schema_version': '1.0', 'worker_id': sys.argv[1], "
        "'isolated': True, 'method': 'orchestrator_eviction', "
        "'confirmed_at': '2026-08-05T01:00:32Z', "
        "'reference': 'orchestrator/event-42'}))\n",
        encoding="utf-8",
    )
    config = tmp_path / "adapter.json"
    config.write_text(
        json.dumps(
            {
                "schema_version": "1.0",
                "command": [sys.executable, str(adapter), "{worker_id}"],
                "timeout_seconds": 5,
            }
        ),
        encoding="utf-8",
    )

    verifier = load_command_isolation_verifier(config)
    evidence = verifier.evidence_for("worker-01")
    assert evidence is not None
    assert evidence.reference == "orchestrator/event-42"

    assert recovery_main(
        [
            "--jobs-dir",
            str(jobs_dir),
            "--isolation-adapter",
            str(config),
            "--observed-at",
            "2026-08-05T01:00:40Z",
            "--apply",
        ]
    ) == 0
    report = json.loads(capsys.readouterr().out)
    assert report["failed_attempts"][0]["error_code"] == "REMOTE_WORKER_LOST"
    assert repository.get_attempt(_task().execution_id, 1).terminal is True
