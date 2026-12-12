"""Deterministic local R4.4 remote lease and restart fault gate."""

from __future__ import annotations

import typing as _typing
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any

from dsnnml.domain.artifacts import ArtifactRef
from dsnnml.service.node_runner import (
    NodeExecutionEnvelope,
    NodeExecutionRequest,
    NodeRuntimeResources,
)
from dsnnml.service.remote_execution_protocol import (
    RemoteNodeState,
    RemoteNodeStatus,
    RemoteNodeTask,
    RemoteResourceRequirements,
)
from dsnnml.service.remote_execution_repository import (
    RemoteExecutionRepository,
    RemoteRepositoryConflictError,
)
from dsnnml.service.remote_recovery import (
    RemoteLeaseReconciler,
    StaticWorkerIsolationVerifier,
    WorkerIsolationEvidence,
)

_IDENTITY = "spiffe://dsnnml.local/fault-gate"
_WORKER_ID = "fault-gate-worker-01"


def run_remote_fault_gate(jobs_dir: Path) -> _typing.Dict[str, Any]:
    """Run D1-D4 against a new dedicated ledger and return an audit report."""
    database = jobs_dir / "remote_control_plane.sqlite3"
    if database.exists():
        raise FileExistsError(f"fault gate refuses an existing ledger: {database}")

    started = datetime.now(timezone.utc)
    lease_expiry = started + timedelta(seconds=11)
    observed_after_expiry = started + timedelta(seconds=20)
    repository = RemoteExecutionRepository(jobs_dir)
    task = _fault_task(started)
    repository.enqueue_task(task, enqueued_at=started)
    repository.register_worker(
        worker_id=_WORKER_ID,
        service_identity=_IDENTITY,
        capabilities=("PODReducer", "python38"),
        cpu_cores=4,
        memory_mb=4096,
        max_slots=1,
        available_slots=1,
        observed_at=started,
    )
    claimed = repository.claim_next(
        worker_id=_WORKER_ID,
        service_identity=_IDENTITY,
        claimed_at=started,
        claim_seconds=5,
    )
    if claimed is None:
        raise RuntimeError("fault gate Worker could not claim its task")
    repository.record_worker_status(
        _running_status(task, sequence=2, occurred_at=started + timedelta(seconds=1), lease_expires_at=lease_expiry),
        reporting_worker_id=_WORKER_ID,
        service_identity=_IDENTITY,
        received_at=started + timedelta(seconds=1),
    )

    cases = []
    reopened = RemoteExecutionRepository(jobs_dir)
    restored = reopened.get_attempt(task.execution_id, task.attempt)
    restart_preserved = (
        restored is not None
        and restored.latest_status.state is RemoteNodeState.RUNNING
        and restored.assigned_worker_id == _WORKER_ID
    )
    cases.append(
        _case(
            "D4_control_plane_restart",
            restart_preserved,
            {"state": restored.latest_status.state.value if restored else "missing"},
        )
    )

    late_status_rejected = False
    try:
        reopened.record_worker_status(
            _running_status(
                task,
                sequence=3,
                occurred_at=observed_after_expiry,
                lease_expires_at=observed_after_expiry + timedelta(seconds=10),
            ),
            reporting_worker_id=_WORKER_ID,
            service_identity=_IDENTITY,
            received_at=observed_after_expiry,
        )
    except RemoteRepositoryConflictError as exc:
        late_status_rejected = "lease expired" in str(exc)

    missing = RemoteLeaseReconciler(
        reopened,
        StaticWorkerIsolationVerifier({}),
    ).reconcile(observed_at=observed_after_expiry, apply=True)
    missing_blocked = (
        len(missing.blocked_workers) == 1
        and missing.blocked_workers[0]["reason"] == "evidence_missing"
        and not reopened.get_attempt(task.execution_id, task.attempt).terminal
    )
    cases.append(
        _case(
            "D1_network_partition_fails_closed",
            late_status_rejected and missing_blocked,
            {
                "late_status_rejected": late_status_rejected,
                "blocked_reason": (
                    missing.blocked_workers[0]["reason"]
                    if missing.blocked_workers
                    else "missing"
                ),
            },
        )
    )

    stale = _verifier(
        confirmed_at=started + timedelta(seconds=5),
        reference="fault-gate/stale-isolation",
    )
    stale_report = RemoteLeaseReconciler(reopened, stale).reconcile(
        observed_at=observed_after_expiry,
        apply=True,
    )
    stale_blocked = (
        len(stale_report.blocked_workers) == 1
        and stale_report.blocked_workers[0]["reason"] == "evidence_stale"
        and not reopened.get_attempt(task.execution_id, task.attempt).terminal
    )
    cases.append(
        _case(
            "D3_stale_evidence_fails_closed",
            stale_blocked,
            {
                "blocked_reason": (
                    stale_report.blocked_workers[0]["reason"]
                    if stale_report.blocked_workers
                    else "missing"
                )
            },
        )
    )

    fresh = _verifier(
        confirmed_at=started + timedelta(seconds=12),
        reference="fault-gate/eviction-01",
    )
    dry_run = RemoteLeaseReconciler(reopened, fresh).reconcile(
        observed_at=observed_after_expiry,
    )
    unchanged_after_dry_run = not reopened.get_attempt(
        task.execution_id,
        task.attempt,
    ).terminal
    applied = RemoteLeaseReconciler(reopened, fresh).reconcile(
        observed_at=observed_after_expiry,
        apply=True,
    )
    final_repository = RemoteExecutionRepository(jobs_dir)
    final = final_repository.get_attempt(task.execution_id, task.attempt)
    worker = final_repository.get_worker(_WORKER_ID)
    safe_terminal = (
        dry_run.eligible_worker_ids == (_WORKER_ID,)
        and unchanged_after_dry_run
        and len(applied.failed_attempts) == 1
        and final is not None
        and final.terminal
        and final.latest_status.state is RemoteNodeState.FAILED
        and final.latest_status.error.code == "REMOTE_WORKER_LOST"
        and final.latest_status.error.details.get("isolation_reference")
        == "fault-gate/eviction-01"
        and worker is not None
        and worker.available_slots == 1
    )
    cases.append(
        _case(
            "D2_verified_isolation_recovery",
            safe_terminal,
            {
                "dry_run_eligible": list(dry_run.eligible_worker_ids),
                "dry_run_mutated": not unchanged_after_dry_run,
                "final_state": final.latest_status.state.value if final else "missing",
                "error_code": (
                    final.latest_status.error.code
                    if final and final.latest_status.error
                    else ""
                ),
                "available_slots": worker.available_slots if worker else -1,
            },
        )
    )

    return {
        "schema_version": "1.0",
        "started_at": _timestamp(started),
        "passed": all(item["passed"] for item in cases),
        "remote_executor_registered": False,
        "scope": "local_deterministic_D1_D4",
        "cases": cases,
        "target_environment_pending": [
            "D5_certificate_rotation_and_revocation",
            "D6_alert_delivery_and_recovery",
        ],
    }


def _fault_task(created_at: datetime) -> RemoteNodeTask:
    artifact = ArtifactRef(
        artifact_id="fault-input",
        uri="s3://dsnnml-fault-gate/run-1/input.npz",
        kind="dataset",
        format="application/x-npz",
        checksum="sha256:" + "a" * 64,
        version="1.0",
    )
    request = NodeExecutionRequest(
        request_id="fault-run:stage-1:pod",
        envelope=NodeExecutionEnvelope(
            graph_id="fault-gate-graph",
            component="PODReducer",
            node_id="pod",
            stage_id="stage-1",
            input_ports=("snapshots",),
            output_ports=("coefficients",),
            inputs={"snapshots": artifact},
            parameters={"rank": 2},
            execution_fingerprint="f" * 64,
        ),
        runtime=NodeRuntimeResources(
            run_id="fault-run",
            workspace_uri="s3://dsnnml-fault-gate/run-1/workspace.json",
            device="cpu",
            metadata={"executor": "remote", "fault_gate": True},
        ),
    )
    return RemoteNodeTask(
        execution_id=request.request_id,
        idempotency_key="fault-run:stage-1:pod:attempt-1",
        attempt=1,
        request=request,
        output_base_uri="s3://dsnnml-fault-gate/run-1/outputs/",
        created_at=_timestamp(created_at),
        timeout_seconds=600,
        lease_seconds=10,
        requirements=RemoteResourceRequirements(
            cpu_cores=2,
            memory_mb=2048,
            capabilities=("PODReducer", "python38"),
        ),
    )


def _running_status(
    task: RemoteNodeTask,
    *,
    sequence: int,
    occurred_at: datetime,
    lease_expires_at: datetime,
) -> RemoteNodeStatus:
    return RemoteNodeStatus(
        execution_id=task.execution_id,
        idempotency_key=task.idempotency_key,
        attempt=task.attempt,
        sequence=sequence,
        state=RemoteNodeState.RUNNING,
        occurred_at=_timestamp(occurred_at),
        worker_id=_WORKER_ID,
        progress=0.1,
        lease_expires_at=_timestamp(lease_expires_at),
    )


def _verifier(*, confirmed_at: datetime, reference: str):
    return StaticWorkerIsolationVerifier(
        {
            _WORKER_ID: WorkerIsolationEvidence(
                worker_id=_WORKER_ID,
                method="orchestrator_eviction",
                confirmed_at=_timestamp(confirmed_at),
                reference=reference,
            )
        }
    )


def _case(name: str, passed: bool, observed: _typing.Dict[str, Any]) -> _typing.Dict[str, Any]:
    return {"name": name, "passed": bool(passed), "observed": observed}


def _timestamp(value: datetime) -> str:
    return value.astimezone(timezone.utc).isoformat().replace("+00:00", "Z")
