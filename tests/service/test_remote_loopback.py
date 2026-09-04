from __future__ import annotations

from dataclasses import replace
from datetime import datetime, timezone

import pytest

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.domain.cancellation import CancellationToken
from dsnnml.service.node_runner import (
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeExecutionResult,
    NodeRunnerRegistry,
    NodeRuntimeResources,
)
from dsnnml.service.remote_artifact_materializer import RemoteArtifactMaterializer
from dsnnml.service.remote_execution_protocol import (
    RemoteNodeCancelRequest,
    RemoteNodeState,
    RemoteNodeTask,
)
from dsnnml.service.remote_loopback import (
    LoopbackArtifactStore,
    LoopbackExecutionFaults,
    LoopbackRemoteWorker,
)

NOW = "2026-08-05T12:00:00+08:00"


class ProbeRunner:
    component = "LoopbackProbe"

    def __init__(self, *, fail=False, cancel_during_run=False):
        self.calls = 0
        self.fail = fail
        self.cancel_during_run = cancel_during_run

    def run(self, context):
        self.calls += 1
        if self.fail:
            raise RuntimeError("runner private diagnostic")
        if self.cancel_during_run:
            context.cancellation_token.request("operator stop")
            context.cancellation_token.raise_if_requested("probe_safe_point")
        source = context.inputs["source"].local_path()
        assert source is not None
        destination = context.runtime.workspace_path("outputs/result.json")
        destination.parent.mkdir()
        destination.write_bytes(source.read_bytes() + b"-trained")
        return NodeExecutionResult(
            metrics={"rows": 1},
            output_artifacts={
                "model": ArtifactRef.from_local_file(
                    "loopback-model",
                    destination,
                    format="application/json",
                )
            },
            outputs={"worker": "loopback"},
        )


def _task(checksum: str) -> RemoteNodeTask:
    input_ref = ArtifactRef(
        artifact_id="loopback-input",
        uri="loopback://inputs/run-1/source.json",
        format="application/json",
        checksum=checksum,
        version="1.0",
    )
    request = NodeExecutionRequest(
        request_id="run-1:stage-1:probe",
        envelope=NodeExecutionEnvelope(
            graph_id="graph-1",
            component="LoopbackProbe",
            node_id="probe",
            stage_id="stage-1",
            input_ports=("source",),
            output_ports=("model",),
            inputs={"source": input_ref},
            parameters={"epochs": 1},
        ),
        runtime=NodeRuntimeResources(
            run_id="run-1",
            workspace_uri="loopback://workspaces/run-1/stage-1/probe",
        ),
    )
    return RemoteNodeTask(
        execution_id=request.request_id,
        idempotency_key="run-1:stage-1:probe:attempt-1",
        attempt=1,
        request=request,
        output_base_uri="loopback://outputs/run-1",
        created_at=NOW,
        timeout_seconds=10,
        lease_seconds=5,
    )


def _setup(tmp_path, *, runner=None, monotonic=None):
    store = LoopbackArtifactStore(tmp_path / "store")
    payload = b'{"value":1}'
    checksum = store.seed_bytes("loopback://inputs/run-1/source.json", payload)
    task = _task(checksum)
    selected_runner = runner or ProbeRunner()
    registry = NodeRunnerRegistry()
    registry.register(selected_runner)
    materializer = RemoteArtifactMaterializer(tmp_path / "workspaces", store)
    kwargs = {}
    if monotonic is not None:
        kwargs["monotonic"] = monotonic
    worker = LoopbackRemoteWorker(
        registry,
        materializer,
        clock=lambda: datetime(2026, 8, 5, 4, 0, tzinfo=timezone.utc),
        **kwargs,
    )
    return store, task, selected_runner, materializer, worker


def test_loopback_store_is_immutable_and_does_not_use_uri_as_path(tmp_path):
    store = LoopbackArtifactStore(tmp_path / "store")
    uri = "loopback://bucket/../../private/data.bin?token=secret"

    checksum = store.seed_bytes(uri, b"payload")

    assert checksum.startswith("sha256:")
    assert store.read_bytes(uri) == b"payload"
    assert "private" not in str(next(store.root.rglob("*")))
    assert store.seed_bytes(uri, b"payload") == checksum
    with pytest.raises(ValueError, match="different content"):
        store.seed_bytes(uri, b"changed")
    with pytest.raises(ValueError, match="loopback scheme"):
        store.seed_bytes("file:///tmp/input", b"payload")


def test_loopback_executes_full_protocol_materialization_and_publish_flow(tmp_path):
    store, task, runner, materializer, worker = _setup(tmp_path)

    record = worker.execute(task)

    assert [status.state for status in record.statuses] == [
        RemoteNodeState.QUEUED,
        RemoteNodeState.RUNNING,
        RemoteNodeState.SUCCEEDED,
    ]
    assert [status.sequence for status in record.statuses] == [1, 2, 3]
    artifact = record.terminal.result.output_artifacts["model"]
    assert artifact.uri.startswith("loopback://outputs/run-1/")
    assert "/attempt-1/model/" in artifact.uri
    assert store.read_bytes(artifact.uri) == b'{"value":1}-trained'
    assert runner.calls == 1
    assert list(materializer.workspace_root.iterdir()) == []


def test_duplicate_attempt_returns_record_without_retraining(tmp_path):
    _, task, runner, _, worker = _setup(tmp_path)

    first = worker.execute(task)
    second = worker.execute(RemoteNodeTask.from_json(task.to_json()))

    assert second == first
    assert runner.calls == 1
    assert worker.get(task.execution_id, task.idempotency_key, task.attempt) == first


def test_attempt_identity_cannot_be_reused_for_different_task(tmp_path):
    _, task, runner, _, worker = _setup(tmp_path)
    worker.execute(task)
    changed = replace(
        task,
        request=replace(
            task.request,
            envelope=replace(task.request.envelope, parameters={"epochs": 2}),
        ),
    )

    with pytest.raises(ValueError, match="reused with a different task"):
        worker.execute(changed)
    assert runner.calls == 1


def test_new_attempt_executes_again_and_uses_new_output_namespace(tmp_path):
    _, task, runner, _, worker = _setup(tmp_path)
    first = worker.execute(task)
    retried = replace(
        task,
        attempt=2,
        idempotency_key="run-1:stage-1:probe:attempt-2",
    )

    second = worker.execute(retried)

    assert runner.calls == 2
    assert "/attempt-1/" in first.terminal.result.output_artifacts["model"].uri
    assert "/attempt-2/" in second.terminal.result.output_artifacts["model"].uri


def test_cancel_message_stops_before_materialization_and_is_idempotent(tmp_path):
    _, task, runner, materializer, worker = _setup(tmp_path)
    cancel = RemoteNodeCancelRequest(
        cancel_id="cancel-run-1-probe-attempt-1",
        execution_id=task.execution_id,
        idempotency_key=task.idempotency_key,
        attempt=task.attempt,
        reason="user requested cancellation",
        requested_at=NOW,
    )

    first = worker.execute(task, cancel_request=cancel)
    second = worker.execute(task, cancel_request=cancel)

    assert [status.state for status in first.statuses] == [
        RemoteNodeState.QUEUED,
        RemoteNodeState.CANCELING,
        RemoteNodeState.CANCELED,
    ]
    assert first.terminal.cancel_safe_point == "loopback_before_materialization"
    assert second == first
    assert runner.calls == 0
    assert list(materializer.workspace_root.iterdir()) == []


def test_runner_cooperative_cancel_reports_canceling_then_safe_point(tmp_path):
    runner = ProbeRunner(cancel_during_run=True)
    _, task, _, materializer, worker = _setup(tmp_path, runner=runner)

    record = worker.execute(task, cancellation_token=CancellationToken())

    assert [status.state for status in record.statuses] == [
        RemoteNodeState.QUEUED,
        RemoteNodeState.RUNNING,
        RemoteNodeState.CANCELING,
        RemoteNodeState.CANCELED,
    ]
    assert record.terminal.cancel_safe_point == "probe_safe_point"
    assert runner.calls == 1
    assert list(materializer.workspace_root.iterdir()) == []


@pytest.mark.parametrize(
    ("faults", "state", "code"),
    [
        (
            LoopbackExecutionFaults(lose_lease_before_runner=True),
            RemoteNodeState.FAILED,
            "REMOTE_WORKER_LOST",
        ),
        (
            LoopbackExecutionFaults(timeout_before_runner=True),
            RemoteNodeState.TIMED_OUT,
            "REMOTE_TIMEOUT",
        ),
    ],
)
def test_loopback_fault_injection_has_deterministic_terminal_state(
    tmp_path,
    faults,
    state,
    code,
):
    _, task, runner, _, worker = _setup(tmp_path)

    record = worker.execute(task, faults=faults)

    assert [item.state for item in record.statuses] == [
        RemoteNodeState.QUEUED,
        RemoteNodeState.RUNNING,
        state,
    ]
    assert record.terminal.error.code == code
    assert runner.calls == 0


def test_elapsed_hard_timeout_discards_runner_output(tmp_path):
    ticks = iter([0.0, 11.0])
    store, task, runner, materializer, worker = _setup(
        tmp_path,
        monotonic=lambda: next(ticks),
    )
    initial_objects = len([path for path in store.root.rglob("*") if path.is_file()])

    record = worker.execute(task)

    assert record.terminal.state is RemoteNodeState.TIMED_OUT
    assert record.terminal.error.code == "REMOTE_TIMEOUT"
    assert record.terminal.result is None
    assert runner.calls == 1
    assert len([path for path in store.root.rglob("*") if path.is_file()]) == initial_objects
    assert list(materializer.workspace_root.iterdir()) == []


@pytest.mark.parametrize("phase", ["download", "publish"])
def test_loopback_transport_failures_map_to_retryable_materialization_error(
    tmp_path,
    phase,
):
    store, task, runner, materializer, worker = _setup(tmp_path)
    if phase == "download":
        store.fail_next_read()
    else:
        store.fail_next_publish()

    record = worker.execute(task)

    assert record.terminal.state is RemoteNodeState.FAILED
    assert record.terminal.error.code == "REMOTE_MATERIALIZATION_FAILED"
    assert record.terminal.error.retryable is True
    assert record.terminal.error.details["phase"] == (
        "input_download" if phase == "download" else "output_publish"
    )
    assert runner.calls == (0 if phase == "download" else 1)
    assert list(materializer.workspace_root.iterdir()) == []


def test_runner_failure_is_stable_and_does_not_expose_private_message(tmp_path):
    runner = ProbeRunner(fail=True)
    _, task, _, materializer, worker = _setup(tmp_path, runner=runner)

    record = worker.execute(task)

    assert record.terminal.state is RemoteNodeState.FAILED
    assert record.terminal.error.code == "REMOTE_EXECUTION_FAILED"
    assert record.terminal.error.details["exception_type"] == "RuntimeError"
    assert "private" not in record.terminal.error.message
    assert list(materializer.workspace_root.iterdir()) == []
