from __future__ import annotations

from dataclasses import replace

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
    validate_remote_cancel_for_task,
    validate_remote_state_transition,
    validate_remote_status_for_task,
    validate_remote_status_progression,
)

NOW = "2026-08-04T12:00:00+08:00"
LEASE = "2026-08-04T12:01:00+08:00"


def _artifact(name="input"):
    return ArtifactRef(
        artifact_id=name,
        uri=f"s3://dsnnml-tests/run-1/{name}.npz",
        kind="dataset",
        format="application/x-npz",
        checksum="sha256:" + "a" * 64,
        version="1.0",
    )


def _node_request():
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


def _task():
    return RemoteNodeTask(
        execution_id="run-1:stage-1:pod",
        idempotency_key="run-1:stage-1:pod:attempt-1",
        attempt=1,
        request=_node_request(),
        output_base_uri="s3://dsnnml-tests/run-1/stage-1/pod/",
        created_at=NOW,
        timeout_seconds=600,
        lease_seconds=30,
        requirements=RemoteResourceRequirements(
            cpu_cores=2,
            memory_mb=2048,
            capabilities=("PODReducer", "python38"),
        ),
    )


def _result():
    return RemoteNodeResult(
        request_id="run-1:stage-1:pod",
        component="PODReducer",
        node_id="pod",
        stage_id="stage-1",
        output_artifacts={
            "coefficients": ArtifactRef(
                artifact_id="run-1-pod-coefficients",
                uri="s3://dsnnml-tests/run-1/stage-1/pod/coefficients.pt",
                kind="stage_output",
                format="application/x-pytorch",
                checksum="sha256:" + "b" * 64,
                version="1.0",
            )
        },
        metrics={"retained_energy": 0.999},
    )


def test_remote_node_task_round_trips_versioned_json():
    task = _task()

    restored = RemoteNodeTask.from_json(task.to_json())

    assert restored == task
    assert restored.requirements.capabilities == ("PODReducer", "python38")


@pytest.mark.parametrize(
    "node_request",
    [
        replace(
            _node_request(),
            runtime=replace(
                _node_request().runtime,
                workspace_uri="file:///C:/jobs/run-1",
            ),
        ),
        replace(
            _node_request(),
            envelope=replace(
                _node_request().envelope,
                inputs={
                    "snapshots": replace(
                        _artifact(),
                        uri="C:/datasets/input.npz",
                    )
                },
            ),
        ),
    ],
)
def test_remote_node_task_rejects_local_workspace_and_artifacts(node_request):
    with pytest.raises(ValueError, match="cannot be a local path|non-file URI"):
        replace(_task(), request=node_request).validate()


def test_remote_node_task_requires_checksum_pinned_inputs():
    request = replace(
        _node_request(),
        envelope=replace(
            _node_request().envelope,
            inputs={"snapshots": replace(_artifact(), checksum="")},
        ),
    )

    with pytest.raises(ValueError, match="checksum is required"):
        replace(_task(), request=request).validate()


def test_remote_node_task_rejects_lease_longer_than_timeout():
    with pytest.raises(ValueError, match="cannot exceed"):
        replace(_task(), timeout_seconds=30, lease_seconds=31).validate()


def test_remote_node_task_uses_request_id_as_logical_execution_id():
    with pytest.raises(ValueError, match="must equal node request_id"):
        replace(_task(), execution_id="another-execution").validate()


def test_remote_resource_requirements_keep_accelerator_fields_consistent():
    with pytest.raises(ValueError, match="configured together"):
        RemoteResourceRequirements(accelerator_kind="gpu").validate()

    resources = RemoteResourceRequirements(
        accelerator_kind="gpu",
        accelerator_count=1,
    )
    assert RemoteResourceRequirements.from_dict(resources.to_dict()) == resources


def test_remote_succeeded_status_round_trips_with_durable_result():
    status = RemoteNodeStatus(
        execution_id="run-1:stage-1:pod",
        idempotency_key="run-1:stage-1:pod:attempt-1",
        attempt=1,
        sequence=3,
        state=RemoteNodeState.SUCCEEDED,
        occurred_at=NOW,
        worker_id="worker-01",
        progress=1.0,
        result=_result(),
    )

    restored = RemoteNodeStatus.from_json(status.to_json())

    assert restored == status
    assert restored.result.output_artifacts["coefficients"].checksum.endswith("b" * 64)
    validate_remote_status_for_task(_task(), restored)


def test_remote_status_must_match_task_identity_attempt_and_output_ports():
    status = RemoteNodeStatus(
        execution_id="run-1:stage-1:pod",
        idempotency_key="run-1:stage-1:pod:attempt-1",
        attempt=1,
        sequence=3,
        state=RemoteNodeState.SUCCEEDED,
        occurred_at=NOW,
        progress=1.0,
        result=_result(),
    )

    with pytest.raises(ValueError, match="idempotency_key does not match"):
        validate_remote_status_for_task(
            _task(),
            replace(status, idempotency_key="another-attempt-key"),
        )
    with pytest.raises(ValueError, match="result identity does not match"):
        validate_remote_status_for_task(
            _task(),
            replace(status, result=replace(_result(), node_id="another-node")),
        )
    with pytest.raises(ValueError, match="output ports do not match"):
        validate_remote_status_for_task(
            _task(),
            replace(status, result=replace(_result(), output_artifacts={})),
        )


def test_remote_status_enforces_terminal_payload_shapes():
    failed = RemoteNodeStatus(
        execution_id="run-1:stage-1:pod",
        idempotency_key="run-1:stage-1:pod:attempt-1",
        attempt=1,
        sequence=3,
        state=RemoteNodeState.FAILED,
        occurred_at=NOW,
        worker_id="worker-01",
        progress=0.4,
        error=RemoteNodeError(
            code="REMOTE_WORKER_LOST",
            message="worker lease expired",
            retryable=True,
        ),
    )
    assert RemoteNodeStatus.from_dict(failed.to_dict()) == failed

    with pytest.raises(ValueError, match="requires only a result"):
        replace(failed, state=RemoteNodeState.SUCCEEDED, error=None).validate()
    with pytest.raises(ValueError, match="requires an error"):
        replace(failed, error=None).validate()
    with pytest.raises(ValueError, match="cancel_safe_point"):
        replace(failed, state=RemoteNodeState.CANCELED, error=None).validate()


def test_running_status_requires_worker_lease_and_aware_timestamps():
    status = RemoteNodeStatus(
        execution_id="run-1:stage-1:pod",
        idempotency_key="run-1:stage-1:pod:attempt-1",
        attempt=1,
        sequence=2,
        state=RemoteNodeState.RUNNING,
        occurred_at=NOW,
        worker_id="worker-01",
        progress=0.2,
        lease_expires_at=LEASE,
    )
    status.validate()

    with pytest.raises(ValueError, match="lease_expires_at is required"):
        replace(status, lease_expires_at="").validate()
    with pytest.raises(ValueError, match="include a timezone"):
        replace(status, occurred_at="2026-08-04T12:00:00").validate()


def test_remote_state_transitions_reject_terminal_reopen_and_regression():
    validate_remote_state_transition("queued", "running")
    validate_remote_state_transition("running", "running")
    validate_remote_state_transition("running", "succeeded")

    with pytest.raises(ValueError, match="invalid remote node state transition"):
        validate_remote_state_transition("succeeded", "running")
    with pytest.raises(ValueError, match="invalid remote node state transition"):
        validate_remote_state_transition("canceling", "running")


def test_remote_status_progression_requires_monotonic_sequence_and_same_attempt():
    running = RemoteNodeStatus(
        execution_id="run-1:stage-1:pod",
        idempotency_key="run-1:stage-1:pod:attempt-1",
        attempt=1,
        sequence=2,
        state=RemoteNodeState.RUNNING,
        occurred_at=NOW,
        worker_id="worker-01",
        progress=0.2,
        lease_expires_at=LEASE,
    )
    canceling = replace(
        running,
        sequence=3,
        state=RemoteNodeState.CANCELING,
        progress=0.3,
    )
    validate_remote_status_progression(running, canceling)

    with pytest.raises(ValueError, match="sequence must increase"):
        validate_remote_status_progression(running, replace(canceling, sequence=2))
    with pytest.raises(ValueError, match="changed attempt"):
        validate_remote_status_progression(running, replace(canceling, attempt=2))


def test_remote_cancel_request_is_idempotent_attempt_scoped_contract():
    cancel = RemoteNodeCancelRequest(
        cancel_id="cancel-run-1-pod-attempt-1",
        execution_id="run-1:stage-1:pod",
        idempotency_key="run-1:stage-1:pod:attempt-1",
        attempt=1,
        reason="user requested cancellation",
        requested_at=NOW,
    )

    restored = RemoteNodeCancelRequest.from_dict(cancel.to_dict())

    assert restored == cancel
    validate_remote_cancel_for_task(_task(), restored)
    with pytest.raises(ValueError, match="attempt does not match"):
        validate_remote_cancel_for_task(_task(), replace(restored, attempt=2))
