from __future__ import annotations

import hashlib
import os
import threading
import time
from dataclasses import replace
from datetime import datetime, timezone

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_runner import (
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRunnerRegistry,
    NodeRuntimeResources,
)
from dsnnml.service.remote_artifact_materializer import RemoteArtifactMaterializer
from dsnnml.service.remote_execution_client import (
    RemoteClaim,
    RemoteRegistrationAcknowledgement,
    RemoteStatusAcknowledgement,
    RemoteTransportError,
)
from dsnnml.service.remote_execution_protocol import (
    RemoteNodeCancelRequest,
    RemoteNodeState,
    RemoteNodeStatus,
    RemoteNodeTask,
    RemoteResourceRequirements,
)
from dsnnml.service.remote_execution_repository import (
    RemoteAttemptRecord,
    RemoteWorkerRecord,
)
from dsnnml.service.remote_loopback import LoopbackArtifactStore
from dsnnml.service.remote_worker import (
    ProductionRemoteWorker,
    ProductionRemoteWorkerConfig,
)
from dsnnml.service.remote_worker_repository import RemoteWorkerReceiptRepository

NOW = "2026-08-06T08:00:00+08:00"


@pytest.mark.parametrize("field", ["cancel_grace_seconds", "reconnect_delay_seconds"])
@pytest.mark.parametrize("value", [True, 0, -1, "2", float("nan"), float("inf"), -float("inf")])
def test_worker_rejects_nonfinite_or_invalid_timing_configuration(field, value):
    config = ProductionRemoteWorkerConfig(runtime_version="test", capabilities=("Probe",), cpu_cores=1, memory_mb=1)
    with pytest.raises(ValueError, match=field + " must be finite and positive"):
        replace(config, **{field: value}).validate()


@pytest.mark.parametrize("value", [1, 0.01, 30.0])
def test_worker_accepts_finite_positive_timing_configuration(value):
    ProductionRemoteWorkerConfig(runtime_version="test", capabilities=("Probe",), cpu_cores=1, memory_mb=1,
                                 cancel_grace_seconds=value, reconnect_delay_seconds=value).validate()


class ProbeRunner:
    component = "WorkerProbe"

    def __init__(self, *, slow=False):
        self.calls = 0
        self.slow = slow

    def run(self, context):
        self.calls += 1
        if self.slow:
            while True:
                context.cancellation_token.raise_if_requested("worker_probe_loop")
                time.sleep(0.01)
        source = context.inputs["source"].local_path()
        destination = context.runtime.workspace_path("outputs/model.json")
        destination.parent.mkdir(parents=True)
        destination.write_bytes(source.read_bytes() + b"-trained")
        return NodeExecutionResult(
            metrics={"calls": self.calls, "process_id": os.getpid()},
            output_artifacts={
                "model": ArtifactRef.from_local_file(
                    "worker-probe-model",
                    destination,
                    format="application/json",
                )
            },
        )


class UncooperativeProbeRunner:
    component = "WorkerProbe"

    def run(self, context):
        del context
        while True:
            time.sleep(0.05)


class InlineProcessExecutor:
    def execute(self, registry, request, *, cancellation_token=None):
        return registry.execute_request(
            request,
            cancellation_token=cancellation_token,
        )


class FakeRemoteControlClient:
    def __init__(
        self,
        claim,
        *,
        cancel_on_sequence=None,
        lose_response_on_sequence=None,
    ):
        self.worker_id = "worker-1"
        self._claim = claim
        self._delivered_claim = False
        self._task = claim.task
        self._fingerprint = claim.task_fingerprint
        self._latest = _queued(self._task)
        self._terminal = False
        self._cancel = None
        self._cancel_acknowledged = False
        self._cancel_on_sequence = cancel_on_sequence
        self._lose_response_on_sequence = lose_response_on_sequence
        self._lost_sequences = set()
        self.status_bodies = {}
        self.registration_slots = []

    def register_worker(self, **kwargs):
        self.registration_slots.append(kwargs["available_slots"])
        return RemoteRegistrationAcknowledgement(
            worker=RemoteWorkerRecord(
                worker_id=self.worker_id,
                service_identity="spiffe://dsnnml/worker-pool-a",
                capabilities=tuple(kwargs["capabilities"]),
                cpu_cores=kwargs["cpu_cores"],
                memory_mb=kwargs["memory_mb"],
                accelerator_kind=kwargs["accelerator_kind"],
                accelerator_count=kwargs["accelerator_count"],
                max_slots=kwargs["max_slots"],
                available_slots=kwargs["available_slots"],
                last_seen_at=NOW,
            ),
            heartbeat_seconds=1,
            minimum_claim_wait_seconds=1,
            maximum_claim_wait_seconds=30,
            server_time=NOW,
            request_id="register-request",
        )

    def poll_claim(self, **kwargs):
        del kwargs
        if self._delivered_claim:
            return None
        self._delivered_claim = True
        return self._claim

    def report_status(self, status, **kwargs):
        del kwargs
        body = status.to_json()
        existing = self.status_bodies.get(status.sequence)
        if existing is not None and existing != body:
            raise AssertionError("test server received conflicting replay")
        if existing is None:
            assert status.sequence == self._latest.sequence + 1
            self.status_bodies[status.sequence] = body
            self._latest = status
            self._terminal = status.state in {
                RemoteNodeState.SUCCEEDED,
                RemoteNodeState.FAILED,
                RemoteNodeState.CANCELED,
                RemoteNodeState.TIMED_OUT,
            }
        if (
            self._cancel_on_sequence == status.sequence
            and self._cancel is None
        ):
            self._cancel = RemoteNodeCancelRequest(
                cancel_id="cancel-1",
                execution_id=self._task.execution_id,
                idempotency_key=self._task.idempotency_key,
                attempt=self._task.attempt,
                reason="operator stop",
                requested_at=NOW,
            )
        if (
            self._lose_response_on_sequence == status.sequence
            and status.sequence not in self._lost_sequences
        ):
            self._lost_sequences.add(status.sequence)
            raise RemoteTransportError(
                "REMOTE_HTTP_TIMEOUT",
                "response was lost after acceptance",
                retryable=True,
            )
        return RemoteStatusAcknowledgement(
            accepted_sequence=self._latest.sequence,
            state=self._latest.state.value,
            pending_cancel=(
                self._cancel if not self._cancel_acknowledged else None
            ),
            server_time=NOW,
            request_id="status-request",
        )

    def get_attempt(self, execution_id, attempt, **kwargs):
        del kwargs
        assert execution_id == self._task.execution_id
        assert attempt == self._task.attempt
        return RemoteAttemptRecord(
            task=self._task,
            task_fingerprint=self._fingerprint,
            latest_status=self._latest,
            assigned_worker_id=self.worker_id,
            claim_expires_at="2026-08-06T08:00:10+08:00",
            lease_expires_at=self._latest.lease_expires_at,
            pending_cancel=(
                self._cancel if not self._cancel_acknowledged else None
            ),
            terminal=self._terminal,
        )

    def acknowledge_cancel(self, cancel_id, **kwargs):
        del kwargs
        assert self._cancel is not None
        assert self._cancel.cancel_id == cancel_id
        self._cancel_acknowledged = True
        return self._cancel

    def set_authoritative_status(self, status):
        self.status_bodies[status.sequence] = status.to_json()
        self._latest = status


def _queued(task):
    return RemoteNodeStatus(
        execution_id=task.execution_id,
        idempotency_key=task.idempotency_key,
        attempt=task.attempt,
        sequence=1,
        state=RemoteNodeState.QUEUED,
        occurred_at=NOW,
    )


def _setup(
    tmp_path,
    *,
    slow=False,
    actual_process=False,
    selected_runner=None,
    worker_clock=None,
    **client_kwargs,
):
    store = LoopbackArtifactStore(tmp_path / "store")
    input_uri = "loopback://inputs/run-1/source.json"
    checksum = store.seed_bytes(input_uri, b'{"value":1}')
    request = NodeExecutionRequest(
        request_id="run-1:stage-1:probe",
        envelope=NodeExecutionEnvelope(
            graph_id="graph-1",
            component="WorkerProbe",
            node_id="probe",
            stage_id="stage-1",
            input_ports=("source",),
            output_ports=("model",),
            inputs={
                "source": ArtifactRef(
                    artifact_id="worker-probe-input",
                    uri=input_uri,
                    format="application/json",
                    checksum=checksum,
                    version="1",
                )
            },
        ),
        runtime=NodeRuntimeResources(
            run_id="run-1",
            workspace_uri="loopback://workspaces/run-1/probe",
        ),
    )
    task = RemoteNodeTask(
        execution_id=request.request_id,
        idempotency_key="run-1:stage-1:probe:attempt-1",
        attempt=1,
        request=request,
        output_base_uri="loopback://outputs/run-1",
        created_at=NOW,
        # Windows spawn imports the Python 3.8/Torch runtime in a fresh process.
        # Keep process-containment tests bounded without conflating cold start
        # latency with the production task timeout path.
        timeout_seconds=20 if actual_process else 5,
        lease_seconds=1,
        requirements=RemoteResourceRequirements(capabilities=("WorkerProbe",)),
    )
    fingerprint = hashlib.sha256(task.to_json().encode("utf-8")).hexdigest()
    claim = RemoteClaim(
        task=task,
        task_fingerprint=fingerprint,
        assigned_worker_id="worker-1",
        claim_expires_at="2026-08-06T08:00:10+08:00",
        server_time=NOW,
        request_id="claim-request",
    )
    client = FakeRemoteControlClient(claim, **client_kwargs)
    runner = selected_runner or ProbeRunner(slow=slow)
    registry = NodeRunnerRegistry()
    registry.register(runner)
    receipts = RemoteWorkerReceiptRepository(
        tmp_path / "worker-state",
        worker_id="worker-1",
    )
    materializer = RemoteArtifactMaterializer(tmp_path / "workspaces", store)
    worker_kwargs = {}
    if not actual_process:
        worker_kwargs["process_executor_factory"] = (
            lambda task: InlineProcessExecutor()
        )
    worker = ProductionRemoteWorker(
        client,
        receipts,
        materializer,
        lambda component: registry,
        ProductionRemoteWorkerConfig(
            runtime_version="test-python-3.8",
            capabilities=("WorkerProbe",),
            cpu_cores=1,
            memory_mb=1024,
            claim_wait_seconds=1,
            claim_seconds=1,
            cancel_grace_seconds=0.1,
        ),
        clock=worker_clock or (lambda: datetime.now(timezone.utc)),
        **worker_kwargs,
    )
    return store, task, client, runner, receipts, materializer, worker


def test_worker_executes_materializes_publishes_and_reports_terminal(tmp_path):
    store, task, client, runner, receipts, materializer, worker = _setup(tmp_path)

    result = worker.run_once()

    assert result.claimed is True
    assert result.executed is True
    assert runner.calls == 1
    assert [client._latest.state, client._latest.sequence] == [
        RemoteNodeState.SUCCEEDED,
        3,
    ]
    artifact = client._latest.result.output_artifacts["model"]
    assert store.read_bytes(artifact.uri) == b'{"value":1}-trained'
    assert receipts.pending_statuses() == ()
    assert list(materializer.workspace_root.iterdir()) == []


def test_worker_default_path_executes_runner_in_spawned_child_process(tmp_path):
    _, _, client, runner, _, materializer, worker = _setup(
        tmp_path,
        actual_process=True,
    )

    worker.run_once()

    assert client._latest.state is RemoteNodeState.SUCCEEDED
    assert client._latest.result.metrics["process_id"] != os.getpid()
    assert runner.calls == 0
    assert list(materializer.workspace_root.iterdir()) == []


def test_worker_uses_server_time_for_lease_despite_local_clock_skew(tmp_path):
    _, _, client, _, _, _, worker = _setup(
        tmp_path,
        worker_clock=lambda: datetime(2030, 1, 1, tzinfo=timezone.utc),
    )

    worker.run_once()

    running = RemoteNodeStatus.from_json(client.status_bodies[2])
    assert running.occurred_at.startswith("2026-08-06T00:00:00")
    assert running.lease_expires_at.startswith("2026-08-06T00:00:01")


def test_lost_terminal_response_replays_after_worker_repository_reopen(tmp_path):
    store, task, client, runner, receipts, materializer, worker = _setup(
        tmp_path,
        lose_response_on_sequence=3,
    )
    worker.run_once()
    assert runner.calls == 1
    assert [item.status.sequence for item in receipts.pending_statuses()] == [3]

    reopened = RemoteWorkerReceiptRepository(
        tmp_path / "worker-state",
        worker_id="worker-1",
    )
    recovered_worker = ProductionRemoteWorker(
        client,
        reopened,
        materializer,
        lambda component: (_ for _ in ()).throw(AssertionError(component)),
        worker._config,
        process_executor_factory=lambda task: InlineProcessExecutor(),
    )
    recovered = recovered_worker.run_once()

    assert recovered.recovered is True
    assert runner.calls == 1
    assert reopened.pending_statuses() == ()
    assert reopened.unreconciled_attempts() == ()
    assert client._latest.state is RemoteNodeState.SUCCEEDED
    assert store.contains(client._latest.result.output_artifacts["model"].uri)


def test_restart_after_running_reports_retryable_failure_without_reexecution(tmp_path):
    _, task, client, runner, receipts, _, worker = _setup(tmp_path)
    receipt = receipts.accept_claim(client._claim)
    running = RemoteNodeStatus(
        execution_id=task.execution_id,
        idempotency_key=task.idempotency_key,
        attempt=task.attempt,
        sequence=receipt.last_sequence + 1,
        state=RemoteNodeState.RUNNING,
        occurred_at=datetime.now(timezone.utc).isoformat(),
        worker_id="worker-1",
        progress=0.2,
        lease_expires_at=(datetime.now(timezone.utc).replace(microsecond=0)).isoformat(),
    )
    running = RemoteNodeStatus.from_dict(
        {
            **running.to_dict(),
            "lease_expires_at": "2099-08-06T08:00:10+00:00",
        }
    )
    receipts.stage_status(running)
    receipts.acknowledge_status(running, accepted_sequence=2)
    client._delivered_claim = True
    client.set_authoritative_status(running)

    recovered = worker.run_once()

    assert recovered.recovered is True
    assert runner.calls == 0
    assert client._latest.state is RemoteNodeState.FAILED
    assert client._latest.error.code == "REMOTE_WORKER_RESTARTED"
    assert client._latest.error.retryable is True


def test_materialization_failure_is_reported_and_workspace_is_cleaned(tmp_path):
    store, _, client, runner, _, materializer, worker = _setup(tmp_path)
    store.fail_next_read()

    worker.run_once()

    assert runner.calls == 0
    assert client._latest.state is RemoteNodeState.FAILED
    assert client._latest.error.code == "REMOTE_MATERIALIZATION_FAILED"
    assert client._latest.error.retryable is True
    assert list(materializer.workspace_root.iterdir()) == []


def test_running_cancel_is_acknowledged_and_reports_safe_point(tmp_path):
    _, _, client, runner, receipts, materializer, worker = _setup(
        tmp_path,
        slow=True,
        cancel_on_sequence=3,
    )

    worker.run_once()

    assert runner.calls == 1
    assert client._cancel_acknowledged is True
    assert client._latest.state is RemoteNodeState.CANCELED
    assert client._latest.cancel_safe_point == "worker_probe_loop"
    assert receipts.pending_cancellations() == ()
    assert [
        RemoteNodeStatus.from_json(client.status_bodies[index]).state
        for index in sorted(client.status_bodies)
    ] == [
        RemoteNodeState.RUNNING,
        RemoteNodeState.RUNNING,
        RemoteNodeState.CANCELING,
        RemoteNodeState.CANCELED,
    ]
    assert list(materializer.workspace_root.iterdir()) == []


def test_uncooperative_child_is_force_canceled_after_grace_period(tmp_path):
    _, _, client, _, receipts, materializer, worker = _setup(
        tmp_path,
        actual_process=True,
        selected_runner=UncooperativeProbeRunner(),
        cancel_on_sequence=3,
    )

    worker.run_once()

    assert client._latest.state is RemoteNodeState.CANCELED
    assert (
        client._latest.cancel_safe_point
        == "node_process_terminated_after_cancel_grace"
    )
    assert receipts.pending_statuses() == ()
    assert list(materializer.workspace_root.iterdir()) == []


def test_daemon_shutdown_contains_child_and_reports_retryable_failure(tmp_path):
    _, _, client, _, receipts, materializer, worker = _setup(
        tmp_path,
        actual_process=True,
        selected_runner=UncooperativeProbeRunner(),
    )
    stop_event = threading.Event()
    timer = threading.Timer(0.2, stop_event.set)
    timer.start()
    try:
        worker.run_once(stop_event=stop_event)
    finally:
        timer.cancel()

    assert client._latest.state is RemoteNodeState.FAILED
    assert client._latest.error.code == "REMOTE_WORKER_SHUTDOWN"
    assert client._latest.error.retryable is True
    termination = client._latest.error.details["process_termination"]
    assert termination["process_terminated"] is True
    assert receipts.pending_statuses() == ()
    assert list(materializer.workspace_root.iterdir()) == []
