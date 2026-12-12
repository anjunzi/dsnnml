"""Reproducible SQLite capacity gate for the remote control-plane baseline."""

from __future__ import annotations

import math
import time
import typing as _typing
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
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
from dsnnml.service.remote_execution_repository import RemoteExecutionRepository


@dataclass(frozen=True)
class RemoteCapacityGateConfig:
    """Frozen R4.4 capacity targets with smaller values allowed for smoke tests."""

    jobs_dir: Path
    worker_count: int = 64
    concurrent_attempts: int = 32
    queued_attempts: int = 1000
    operations_per_second: int = 20
    duration_seconds: float = 300.0
    claim_p95_seconds: float = 0.5
    status_p95_seconds: float = 0.5
    operation_p99_seconds: float = 1.0
    restart_recovery_seconds: float = 30.0

    def validate(self) -> None:
        for name, value in {
            "worker_count": self.worker_count,
            "concurrent_attempts": self.concurrent_attempts,
            "queued_attempts": self.queued_attempts,
            "operations_per_second": self.operations_per_second,
        }.items():
            if not isinstance(value, int) or isinstance(value, bool) or value < 1:
                raise ValueError(f"remote capacity {name} must be positive")
        if self.concurrent_attempts > self.worker_count:
            raise ValueError("concurrent_attempts cannot exceed worker_count")
        if self.concurrent_attempts > self.queued_attempts:
            raise ValueError("concurrent_attempts cannot exceed queued_attempts")
        for name, value in {
            "duration_seconds": self.duration_seconds,
            "claim_p95_seconds": self.claim_p95_seconds,
            "status_p95_seconds": self.status_p95_seconds,
            "operation_p99_seconds": self.operation_p99_seconds,
            "restart_recovery_seconds": self.restart_recovery_seconds,
        }.items():
            if not isinstance(value, (int, float)) or isinstance(value, bool) or value <= 0:
                raise ValueError(f"remote capacity {name} must be positive")


def run_remote_capacity_gate(config: RemoteCapacityGateConfig) -> _typing.Dict[str, Any]:
    """Run the capacity workload in a new ledger and return a machine-readable report."""
    config.validate()
    database = config.jobs_dir / "remote_control_plane.sqlite3"
    if database.exists():
        raise FileExistsError(f"capacity gate refuses an existing ledger: {database}")
    started_wall = datetime.now(timezone.utc)
    repository = RemoteExecutionRepository(config.jobs_dir)
    identity = "spiffe://dsnnml.local/capacity-gate"
    capabilities = ("PODReducer", "python38")
    for index in range(config.worker_count):
        repository.register_worker(
            worker_id=_worker_id(index),
            service_identity=identity,
            capabilities=capabilities,
            cpu_cores=4,
            memory_mb=8192,
            max_slots=1,
            available_slots=1,
            observed_at=started_wall,
        )
    for index in range(config.queued_attempts):
        repository.enqueue_task(_capacity_task(index, started_wall))

    claim_latencies = []
    claimed = []

    def initial_claim(index: int):
        before = time.perf_counter()
        record = repository.claim_next(
            worker_id=_worker_id(index),
            service_identity=identity,
            claim_seconds=30,
        )
        return index, record, time.perf_counter() - before

    with ThreadPoolExecutor(max_workers=config.concurrent_attempts) as pool:
        for index, record, latency in pool.map(
            initial_claim,
            range(config.concurrent_attempts),
        ):
            claim_latencies.append(latency)
            if record is None:
                raise RuntimeError(f"capacity Worker {_worker_id(index)} received no task")
            claimed.append(record)

    duplicate_claims = len(claimed) - len(
        {(item.task.execution_id, item.task.attempt) for item in claimed}
    )
    sequences = [1] * config.concurrent_attempts
    status_latencies = []
    for index, record in enumerate(claimed):
        sequences[index] += 1
        status_latencies.append(
            _record_running(
                repository,
                record.task,
                worker_id=_worker_id(index),
                identity=identity,
                sequence=sequences[index],
            )
        )

    traffic_started = time.perf_counter()
    operation_target = max(
        1,
        int(math.ceil(config.operations_per_second * config.duration_seconds)),
    )
    saturated_claim_misses = 0
    claim_cursor = 0
    status_cursor = 0
    traffic_status_updates = [0] * config.concurrent_attempts
    for operation_index in range(operation_target):
        due = traffic_started + operation_index / config.operations_per_second
        remaining = due - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        if operation_index % 2 == 0:
            worker_index = claim_cursor % config.concurrent_attempts
            claim_cursor += 1
            before = time.perf_counter()
            record = repository.claim_next(
                worker_id=_worker_id(worker_index),
                service_identity=identity,
                claim_seconds=30,
            )
            claim_latencies.append(time.perf_counter() - before)
            if record is None:
                saturated_claim_misses += 1
            else:
                duplicate_claims += 1
        else:
            worker_index = status_cursor % config.concurrent_attempts
            status_cursor += 1
            traffic_status_updates[worker_index] += 1
            sequences[worker_index] += 1
            status_latencies.append(
                _record_running(
                    repository,
                    claimed[worker_index].task,
                    worker_id=_worker_id(worker_index),
                    identity=identity,
                    sequence=sequences[worker_index],
                )
            )
    traffic_elapsed = max(time.perf_counter() - traffic_started, 1e-9)

    snapshot = repository.metrics_snapshot(worker_stale_seconds=600)
    restart_started = time.perf_counter()
    reopened = RemoteExecutionRepository(config.jobs_dir)
    restored = reopened.metrics_snapshot(worker_stale_seconds=600)
    restart_elapsed = time.perf_counter() - restart_started

    all_latencies = claim_latencies + status_latencies
    claim_p95 = _percentile(claim_latencies, 0.95)
    status_p95 = _percentile(status_latencies, 0.95)
    operation_p99 = _percentile(all_latencies, 0.99)
    actual_rate = operation_target / traffic_elapsed
    violations = []
    if snapshot.workers_registered != config.worker_count:
        violations.append("worker_registration_count")
    if snapshot.active_leases != config.concurrent_attempts:
        violations.append("active_lease_count")
    if (
        status_cursor >= config.concurrent_attempts
        and min(traffic_status_updates) < 1
    ):
        violations.append("status_distribution")
    if duplicate_claims:
        violations.append("duplicate_claim")
    if claim_p95 >= config.claim_p95_seconds:
        violations.append("claim_p95")
    if status_p95 >= config.status_p95_seconds:
        violations.append("status_p95")
    if operation_p99 >= config.operation_p99_seconds:
        violations.append("operation_p99")
    if actual_rate < config.operations_per_second * 0.95:
        violations.append("operation_rate")
    if restart_elapsed >= config.restart_recovery_seconds:
        violations.append("restart_recovery")
    if restored.attempts_by_state != snapshot.attempts_by_state:
        violations.append("restart_state_mismatch")

    return {
        "schema_version": "1.0",
        "started_at": started_wall.isoformat().replace("+00:00", "Z"),
        "passed": not violations,
        "remote_executor_registered": False,
        "config": {
            "worker_count": config.worker_count,
            "concurrent_attempts": config.concurrent_attempts,
            "queued_attempts": config.queued_attempts,
            "operations_per_second": config.operations_per_second,
            "duration_seconds": config.duration_seconds,
        },
        "observed": {
            "workers_registered": snapshot.workers_registered,
            "active_leases": snapshot.active_leases,
            "expired_leases": snapshot.expired_leases,
            "queued_attempts": snapshot.attempts_by_state.get("queued", 0),
            "saturated_claim_misses": saturated_claim_misses,
            "duplicate_claims": duplicate_claims,
            "claim_operations": len(claim_latencies),
            "status_operations": len(status_latencies),
            "minimum_traffic_status_updates_per_active_worker": min(
                traffic_status_updates
            ),
            "actual_operations_per_second": actual_rate,
            "claim_p95_seconds": claim_p95,
            "status_p95_seconds": status_p95,
            "operation_p99_seconds": operation_p99,
            "restart_recovery_seconds": restart_elapsed,
        },
        "violations": violations,
    }


def _capacity_task(index: int, created_at: datetime) -> RemoteNodeTask:
    name = f"capacity-{index:05d}"
    artifact = ArtifactRef(
        artifact_id=f"input-{index:05d}",
        uri=f"s3://dsnnml-capacity/{name}/input.npz",
        kind="dataset",
        format="application/x-npz",
        checksum="sha256:" + format(index, "064x"),
        version="1.0",
    )
    request = NodeExecutionRequest(
        request_id=f"{name}:stage:pod",
        envelope=NodeExecutionEnvelope(
            graph_id="capacity-graph",
            component="PODReducer",
            node_id="pod",
            stage_id="stage",
            input_ports=("snapshots",),
            output_ports=("coefficients",),
            inputs={"snapshots": artifact},
            parameters={"rank": 2},
            execution_fingerprint=format(index + 1, "064x"),
        ),
        runtime=NodeRuntimeResources(
            run_id=name,
            workspace_uri=f"s3://dsnnml-capacity/{name}/workspace.json",
            device="cpu",
            metadata={"executor": "remote", "capacity_gate": True},
        ),
    )
    return RemoteNodeTask(
        execution_id=request.request_id,
        idempotency_key=f"{name}:attempt-1",
        attempt=1,
        request=request,
        output_base_uri=f"s3://dsnnml-capacity/{name}/outputs/",
        created_at=created_at.isoformat(),
        timeout_seconds=900,
        lease_seconds=60,
        requirements=RemoteResourceRequirements(
            cpu_cores=2,
            memory_mb=2048,
            capabilities=("PODReducer", "python38"),
        ),
    )


def _record_running(repository, task, *, worker_id, identity, sequence) -> float:
    now = datetime.now(timezone.utc)
    status = RemoteNodeStatus(
        execution_id=task.execution_id,
        idempotency_key=task.idempotency_key,
        attempt=task.attempt,
        sequence=sequence,
        state=RemoteNodeState.RUNNING,
        occurred_at=now.isoformat(),
        worker_id=worker_id,
        progress=0.1,
        lease_expires_at=(now + timedelta(seconds=60)).isoformat(),
    )
    before = time.perf_counter()
    repository.record_worker_status(
        status,
        reporting_worker_id=worker_id,
        service_identity=identity,
        received_at=now,
    )
    return time.perf_counter() - before


def _worker_id(index: int) -> str:
    return f"capacity-worker-{index:03d}"


def _percentile(values: _typing.List[float], percentile: float) -> float:
    if not values:
        return 0.0
    ordered = sorted(values)
    index = max(0, min(len(ordered) - 1, math.ceil(percentile * len(ordered)) - 1))
    return ordered[index]
