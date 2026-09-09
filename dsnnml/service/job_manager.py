# dsnnml/service/job_manager.py
"""
JobManager：任务登记簿 + 磁盘持久化 + 后台 worker。

职责边界：只管「受理→排队→执行体→落状态」，不含训练逻辑（在 JobRunner 里）。
每个任务一个目录 jobs_dir/<job_id>/，内含：
    status.json   任务状态（可重启后由 list() 扫描复原）
    events.jsonl  TrainingLogger 事件流（由 runner 写）
    card.json     模型卡片（由 runner 写）

并发：ThreadPoolExecutor(max_workers=1) 默认调度串行，尊重单 GPU；Runner 默认在线程中
执行，也可显式使用 spawn 隔离进程以支持取消宽限期后的强制终止和整体硬超时。提交即返回，
HTTP 处理器不阻塞。状态变更加锁保护内存视图，同时写 status.json 持久化。
"""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import os
import queue
import re
import threading
import time
import uuid
from concurrent.futures import Future, ThreadPoolExecutor
from dataclasses import replace
from datetime import datetime, timedelta, timezone
from pathlib import Path
from typing import Any, Optional

from dsnnml.domain.cancellation import (
    CancellationRequested,
    CancellationToken,
)
from dsnnml.service.acceptance import (
    evaluate_acceptance,
    variable_units_from_bindings,
)
from dsnnml.service.checkpoint_index import CheckpointIndex
from dsnnml.service.compute_device import ComputeDeviceRuntime
from dsnnml.service.order_repository import (
    OrderConflictError,
    ProductionOrderRepository,
)
from dsnnml.service.process_tree import (
    close_windows_job,
    create_windows_job,
    isolate_current_process_group,
    terminate_process_tree,
    terminate_windows_job_object,
)
from dsnnml.service.runner import DefaultJobRunner, JobContext, JobRunner
from dsnnml.service.stage_manifest import StageManifestStore

_BEIJING_TIMEZONE = timezone(timedelta(hours=8))
_LOGGER = logging.getLogger(__name__)


def _beijing_now() -> str:
    """Return one second-resolution ISO 8601 task timestamp in UTC+08:00."""
    return datetime.now(_BEIJING_TIMEZONE).isoformat(timespec="seconds")


def _utc_now() -> str:
    """Keep event and artifact-audit timestamps on the canonical UTC clock."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _timestamp_sort_key(value: Any) -> float:
    """Sort legacy UTC and current UTC+08:00 task timestamps by instant."""
    raw = str(value or "")
    try:
        parsed = datetime.fromisoformat(raw.replace("Z", "+00:00"))
    except ValueError:
        return float("-inf")
    if parsed.tzinfo is None:
        parsed = parsed.replace(tzinfo=_BEIJING_TIMEZONE)
    return parsed.timestamp()


class JobStatus:
    PENDING = "pending"
    RUNNING = "running"
    SUCCEEDED = "succeeded"
    FAILED = "failed"
    CANCELING = "canceling"
    CANCELED = "canceled"


class JobNotRetryableError(ValueError):
    """The source run is not in a state accepted by the retry endpoint."""


class JobNotCancelableError(ValueError):
    """The run is terminal or is not owned by this service process."""


class IsolatedRunnerError(RuntimeError):
    """The isolated child process failed before returning a valid result."""


class IsolatedRunnerTimeoutError(IsolatedRunnerError):
    """The isolated child exceeded its configured wall-clock timeout."""


def _isolated_runner_entry(
    runner: JobRunner,
    context: JobContext,
    cancel_event: Any,
    start_event: Any,
    result_queue: Any,
) -> None:
    """Execute one runner in a spawn-safe child process."""
    isolate_current_process_group()
    start_event.wait()
    child_context = replace(
        context,
        cancellation_token=CancellationToken(event=cancel_event),
    )
    try:
        summary = runner(child_context) or {}
        result_queue.put({"status": "succeeded", "summary": summary})
    except CancellationRequested as exc:
        result_queue.put(
            {
                "status": "canceled",
                "safe_point": exc.safe_point,
                "reason": exc.reason,
            }
        )
    except BaseException as exc:  # noqa: BLE001 - child must report all exits
        result_queue.put(
            {
                "status": "failed",
                "error": f"{type(exc).__name__}: {exc}",
            }
        )


_DEFAULT_SHARED = (
    Path(__file__).parent.parent.parent / "configs" / "shared_defaults.yaml"
)


class JobManager:
    def __init__(
        self,
        jobs_dir: str | Path,
        runner: JobRunner | None = None,
        max_workers: int = 1,
        shared_defaults_path: str | Path | None = None,
        execution_mode: str = "thread",
        cancel_grace_seconds: float = 30.0,
        run_timeout_seconds: float | None = None,
        compute_devices: ComputeDeviceRuntime | None = None,
        checkpoint_retention_days: int | None = None,
        checkpoint_retention_per_identity: int = 3,
    ):
        if execution_mode not in {"thread", "process"}:
            raise ValueError("execution_mode must be 'thread' or 'process'")
        if cancel_grace_seconds <= 0:
            raise ValueError("cancel_grace_seconds must be greater than zero")
        if run_timeout_seconds is not None and run_timeout_seconds <= 0:
            raise ValueError("run_timeout_seconds must be greater than zero")
        if execution_mode == "thread" and run_timeout_seconds is not None:
            raise ValueError(
                "run_timeout_seconds requires execution_mode='process'"
            )
        if checkpoint_retention_days is not None and (
            isinstance(checkpoint_retention_days, bool)
            or checkpoint_retention_days <= 0
        ):
            raise ValueError("checkpoint_retention_days must be greater than zero")
        if (
            isinstance(checkpoint_retention_per_identity, bool)
            or checkpoint_retention_per_identity <= 0
        ):
            raise ValueError(
                "checkpoint_retention_per_identity must be greater than zero"
            )
        self.jobs_dir = Path(jobs_dir)
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._runner: JobRunner = runner or DefaultJobRunner()
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._shared_defaults = str(shared_defaults_path or _DEFAULT_SHARED)
        self._execution_mode = execution_mode
        self._cancel_grace_seconds = float(cancel_grace_seconds)
        self._run_timeout_seconds = (
            float(run_timeout_seconds)
            if run_timeout_seconds is not None
            else None
        )
        self._compute_devices = compute_devices or ComputeDeviceRuntime()
        self._mp_context = (
            multiprocessing.get_context("spawn")
            if execution_mode == "process"
            else None
        )
        self._lock = threading.Lock()
        self._order_submit_lock = threading.Lock()
        self._retry_lock = threading.Lock()
        self._jobs: dict[str, dict[str, Any]] = {}
        self._futures: dict[str, Future[Any]] = {}
        self._cancel_tokens: dict[str, CancellationToken] = {}
        self._orders = ProductionOrderRepository(self.jobs_dir)
        self._checkpoint_index = CheckpointIndex(self.jobs_dir)
        self._checkpoint_index.rebuild()
        self.checkpoint_retention_report = None
        if checkpoint_retention_days is not None:
            protected = {
                str(info["job_id"])
                for info in self._orders.list_runs()
                if info.get("status")
                in (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.CANCELING)
            }
            self.checkpoint_retention_report = self._checkpoint_index.prune_epochs(
                max_candidates_per_identity=checkpoint_retention_per_identity,
                max_age_days=checkpoint_retention_days,
                protected_job_ids=protected,
            )
        self._recover_orphans()

    def _recover_orphans(self) -> None:
        """重启恢复：上次进程残留的 PENDING/RUNNING 任务已无 worker 在跑，
        判定为「被中断」标记 FAILED，避免状态永久卡在运行中。"""
        for info in self._orders.list_runs():
            orphan_status = info.get("status")
            if orphan_status in (
                JobStatus.PENDING,
                JobStatus.RUNNING,
                JobStatus.CANCELING,
            ):
                if orphan_status == JobStatus.CANCELING:
                    info["artifact_quarantine"] = (
                        self._quarantine_final_artifacts(
                            info["job_id"],
                            reason=str(info.get("cancel_reason") or ""),
                            safe_point="service_restart_recovery",
                        )
                    )
                info["status"] = JobStatus.FAILED
                info["finished_at"] = _beijing_now()
                info["error"] = "服务重启前被中断（孤儿任务，无 worker 接管）"
                try:
                    self._persist(info)
                except (OSError, ValueError):
                    continue

    # ── 路径辅助 ────────────────────────────────────────────────
    def _job_dir(self, job_id: str) -> Path:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", job_id):
            raise ValueError("invalid job_id")
        return self.jobs_dir / job_id

    def events_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "events.jsonl"

    def card_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "card.json"

    def order_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "order.json"

    def model_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "onnx" / "blackbox_step.onnx"

    def bundle_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "bundle" / "reduction_bundle.zip"

    def _status_path(self, job_id: str) -> Path:
        return self._job_dir(job_id) / "status.json"

    # ── 状态读写 ────────────────────────────────────────────────
    def _persist(self, info: dict[str, Any]) -> None:
        # SQLite owns run state. A missing/unwritable compatibility directory
        # must not prevent admission failures or restart recovery from persisting.
        self._orders.upsert_run(info)
        path = self._status_path(info["job_id"])
        temporary = path.with_name(f".status-{uuid.uuid4().hex}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(
                json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8"
            )
            temporary.replace(path)
        except OSError as exc:
            _LOGGER.warning("Could not write run status snapshot %s: %s", path, exc)
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def _set(self, job_id: str, **changes: Any) -> dict[str, Any]:
        with self._lock:
            info = self._jobs[job_id]
            info.update(changes)
            self._persist(info)
            return dict(info)

    # ── 提交 ────────────────────────────────────────────────────
    def submit(
        self,
        config_path: str | None,
        device: str = "cpu",
        shared_defaults_path: str | None = None,
        job_id: str | None = None,
        overrides: dict[str, Any] | None = None,
        production_order: dict[str, Any] | None = None,
        lineage: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        info = self._build_submission_info(
            config_path=config_path,
            device=device,
            shared_defaults_path=shared_defaults_path,
            job_id=job_id,
            overrides=overrides,
            production_order=production_order,
            lineage=lineage,
        )
        return self._enqueue_run(info, production_order)

    def _build_submission_info(
        self,
        *,
        config_path: str | None,
        device: str,
        shared_defaults_path: str | None = None,
        job_id: str | None = None,
        overrides: dict[str, Any] | None = None,
        production_order: dict[str, Any] | None = None,
        lineage: dict[str, Any] | None = None,
    ) -> dict[str, Any]:
        """Freeze the complete run snapshot before durable admission."""
        device = self._compute_devices.resolve(device)
        job_id = job_id or uuid.uuid4().hex[:12]
        config_path = self._validate_execution_config(
            config_path,
            production_order,
        )
        resolved_shared_defaults = (
            str(shared_defaults_path or self._shared_defaults)
            if config_path
            else ""
        )
        lineage = dict(lineage or {})
        return {
            "job_id": job_id,
            "status": JobStatus.PENDING,
            "subject_id": "",
            "device": device,
            "config_path": config_path,
            "shared_defaults_path": resolved_shared_defaults,
            "overrides": dict(overrides or {}),
            "submitted_at": _beijing_now(),
            "started_at": None,
            "finished_at": None,
            "error": None,
            "cancel_reason": "",
            "cancel_safe_point": "",
            "artifact_quarantine": {},
            "summary": {},
            "acceptance_status": "not_requested",
            "acceptance": {},
            "order_id": (production_order or {}).get("order_id", ""),
            "order_name": (production_order or {}).get("name", ""),
            "source_job_id": str(lineage.get("source_job_id") or ""),
            "root_job_id": str(lineage.get("root_job_id") or job_id),
            "attempt": int(lineage.get("attempt") or 1),
            "retry_reason": str(lineage.get("retry_reason") or ""),
            "retry_idempotency_key": str(
                lineage.get("retry_idempotency_key") or ""
            ),
            "retry_request_fingerprint": str(
                lineage.get("retry_request_fingerprint") or ""
            ),
            "execution_mode": self._execution_mode,
            "cancel_grace_seconds": self._cancel_grace_seconds,
            "run_timeout_seconds": self._run_timeout_seconds,
            "process_termination": {},
        }

    def _enqueue_run(
        self,
        info: dict[str, Any],
        production_order: dict[str, Any] | None,
        *,
        reserved: bool = False,
    ) -> dict[str, Any]:
        """Dispatch an admitted run once; synchronous failures remain retryable."""
        job_id = info["job_id"]
        with self._lock:
            if (
                job_id in self._jobs
                or (not reserved and (
                    self._orders.get_run(job_id) is not None
                    or self._status_path(job_id).exists()
                ))
            ):
                raise OrderConflictError(f"job_id already exists: {job_id}")
            if reserved and self._orders.get_run(job_id) != info:
                raise OrderConflictError(f"reserved run changed before dispatch: {job_id}")
            self._jobs[job_id] = info
            token = CancellationToken()
            self._cancel_tokens[job_id] = token
            try:
                self._job_dir(job_id).mkdir(parents=True, exist_ok=True)
                if production_order is not None:
                    self.order_path(job_id).write_text(
                        json.dumps(production_order, ensure_ascii=False, indent=2),
                        encoding="utf-8",
                    )
                self._persist(info)
                future = self._pool.submit(
                    self._run, job_id, info["config_path"],
                    info["shared_defaults_path"], info["device"],
                    dict(info["overrides"]), dict(production_order or {}),
                    info["source_job_id"], token,
                )
                self._futures[job_id] = future
            except Exception as exc:
                info.update(
                    status=JobStatus.FAILED,
                    finished_at=_beijing_now(),
                    error=f"Run dispatch failed: {type(exc).__name__}: {exc}",
                )
                self._futures.pop(job_id, None)
                self._cancel_tokens.pop(job_id, None)
                self._persist(info)
                raise
        return dict(info)

    def cancel(self, job_id: str, *, reason: str = "") -> dict[str, Any]:
        """Cancel queued work immediately or request cooperative stop."""
        existing = self.get(job_id)
        if existing is None:
            raise KeyError(job_id)
        immediate = False
        with self._lock:
            info = self._jobs.get(job_id)
            if info is None:
                raise JobNotCancelableError(
                    "only jobs owned by the current service process can be "
                    f"canceled; {job_id} is {existing.get('status', 'unknown')}"
                )
            status = info.get("status")
            if status == JobStatus.CANCELING:
                return dict(info)
            if status not in (JobStatus.PENDING, JobStatus.RUNNING):
                raise JobNotCancelableError(
                    "only pending or running jobs can be canceled; "
                    f"{job_id} is {status}"
                )
            token = self._cancel_tokens.get(job_id)
            if token is None:
                raise JobNotCancelableError(
                    f"job has no live cancellation token: {job_id}"
                )
            future = self._futures.get(job_id)
            token.request(reason)
            immediate = bool(
                status == JobStatus.PENDING
                and future is not None
                and future.cancel()
            )
            if immediate:
                info.update(
                    status=JobStatus.CANCELING,
                    cancel_reason=token.reason,
                    error=None,
                )
                self._futures.pop(job_id, None)
                self._cancel_tokens.pop(job_id, None)
            else:
                info.update(
                    status=JobStatus.CANCELING,
                    cancel_reason=token.reason,
                    error=None,
                )
            self._persist(info)
            result = dict(info)
        if immediate:
            result = self._finalize_canceled(
                job_id,
                reason=result["cancel_reason"],
                safe_point="executor_queue",
            )
        return result

    def submit_production_order(
        self,
        *,
        order: dict[str, Any],
        config_path: str | None,
        device: str = "cpu",
        shared_defaults_path: str | None = None,
        overrides: dict[str, Any] | None = None,
        idempotency_key: str | None = None,
    ) -> tuple[dict[str, Any], str, bool]:
        """Persist an immutable order and submit its first run atomically.

        The dedicated lock closes the small race between reserving an
        idempotency key and creating the corresponding job.
        """
        device = self._compute_devices.resolve(device)
        config_path = self._validate_execution_config(config_path, order)
        normalized_overrides = dict(overrides or {})
        fingerprint = self._orders.request_fingerprint(
            order,
            config_path=config_path,
            shared_defaults_path=(
                shared_defaults_path if config_path else None
            ),
            device=device,
            overrides=normalized_overrides,
        )
        with self._order_submit_lock:
            proposed_job_id = uuid.uuid4().hex[:12]
            initial_run = self._build_submission_info(
                config_path=config_path,
                device=device,
                shared_defaults_path=shared_defaults_path,
                job_id=proposed_job_id,
                overrides=normalized_overrides,
                production_order=order,
            )
            record, replayed = self._orders.reserve(
                order=order,
                job_id=proposed_job_id,
                request_fingerprint=fingerprint,
                idempotency_key=idempotency_key,
                initial_run=initial_run,
            )
            order_id = record["order"]["order_id"]
            job_id = record["latest_job_id"]
            if replayed:
                existing = self.get(job_id)
                if existing is None:
                    # Older releases could commit the order without its run.
                    # reserve() has already proved an identical request under
                    # the submission lock, so its execution snapshot is usable
                    # for an explicit retry, never for automatic dispatch.
                    existing = dict(initial_run)
                    existing.update(
                        job_id=job_id,
                        root_job_id=job_id,
                        order_id=order_id,
                        order_name=str(record["order"].get("name") or ""),
                        submitted_at=(
                            record.get("created_at") or initial_run["submitted_at"]
                        ),
                        status=JobStatus.FAILED,
                        finished_at=_beijing_now(),
                        error="Run admission interrupted before initial run persistence",
                    )
                    self._persist(existing)
                return existing, order_id, True
            info = self._enqueue_run(initial_run, order, reserved=True)
            return info, order_id, False

    @staticmethod
    def _validate_execution_config(
        config_path: str | None,
        production_order: dict[str, Any] | None,
    ) -> str:
        """Normalize the optional YAML bridge and enforce runner requirements."""
        normalized = str(config_path or "")
        if not normalized.strip():
            normalized = ""
        if production_order is not None:
            from dsnnml.domain.execution import GraphExecutionProfile
            from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph

            graph = ModelGraph.from_dict(production_order["recipe_snapshot"])
            profile = GraphExecutionProfile.compile(
                graph,
                ExecutionPlanner.build(graph),
            )
            if not profile.requires_legacy_config:
                return ""
        if normalized:
            if not Path(normalized).is_file():
                raise FileNotFoundError(f"配置文件不存在: {normalized}")
            return normalized
        raise FileNotFoundError("当前执行形状需要 config_path 兼容配置")

    def retry(
        self,
        source_job_id: str,
        *,
        idempotency_key: str | None = None,
        reason: str = "",
    ) -> tuple[dict[str, Any], bool]:
        """Create a new run from a failed run's immutable execution snapshot."""
        with self._retry_lock:
            source = self.get(source_job_id)
            if source is None:
                raise KeyError(source_job_id)
            if source.get("status") != JobStatus.FAILED:
                raise JobNotRetryableError(
                    "only failed jobs can be retried; "
                    f"{source_job_id} is {source.get('status', 'unknown')}"
                )

            fingerprint_payload = {
                "source_job_id": source_job_id,
                "reason": reason,
            }
            canonical = json.dumps(
                fingerprint_payload,
                ensure_ascii=False,
                sort_keys=True,
                separators=(",", ":"),
            ).encode("utf-8")
            fingerprint = hashlib.sha256(canonical).hexdigest()
            if idempotency_key:
                retry_identity = (
                    f"{source_job_id}\0{idempotency_key}".encode()
                )
                retry_job_id = (
                    "retry-" + hashlib.sha256(retry_identity).hexdigest()[:20]
                )
                existing = self.get(retry_job_id)
                if existing is not None:
                    if (
                        existing.get("source_job_id") != source_job_id
                        or existing.get("retry_request_fingerprint")
                        != fingerprint
                    ):
                        raise OrderConflictError(
                            "idempotency_key was already used for a different "
                            "retry request"
                        )
                    return existing, True
            else:
                retry_job_id = uuid.uuid4().hex[:12]

            order: dict[str, Any] = {}
            order_id = str(source.get("order_id") or "")
            if order_id:
                record = self._orders.get(order_id)
                if record is not None:
                    order = dict(record["order"])
                else:
                    order_path = self.order_path(source_job_id)
                    if order_path.exists():
                        order = json.loads(order_path.read_text(encoding="utf-8"))

            try:
                source_attempt = int(source.get("attempt") or 1)
            except (TypeError, ValueError):
                source_attempt = 1
            info = self.submit(
                config_path=str(source.get("config_path") or ""),
                device=str(source.get("device") or "cpu"),
                shared_defaults_path=(
                    str(source.get("shared_defaults_path"))
                    if source.get("shared_defaults_path")
                    else self._shared_defaults
                ),
                job_id=retry_job_id,
                overrides=dict(source.get("overrides") or {}),
                production_order=order or None,
                lineage={
                    "source_job_id": source_job_id,
                    "root_job_id": (
                        str(source.get("root_job_id") or source_job_id)
                    ),
                    "attempt": source_attempt + 1,
                    "retry_reason": reason,
                    "retry_idempotency_key": idempotency_key or "",
                    "retry_request_fingerprint": fingerprint,
                },
            )
            return info, False

    # ── 后台执行 ────────────────────────────────────────────────
    def _run(
        self,
        job_id: str,
        config_path: str,
        shared_defaults_path: str,
        device: str,
        overrides: dict[str, Any],
        production_order: dict[str, Any],
        source_job_id: str,
        cancellation_token: CancellationToken,
    ) -> None:
        canceled_before_start = False
        with self._lock:
            info = self._jobs[job_id]
            if cancellation_token.is_requested:
                info.update(
                    status=JobStatus.CANCELING,
                    cancel_reason=cancellation_token.reason,
                    error=None,
                )
                canceled_before_start = True
            else:
                info.update(
                    status=JobStatus.RUNNING,
                    started_at=_beijing_now(),
                )
            self._persist(info)
        if canceled_before_start:
            self._finalize_canceled(
                job_id,
                reason=cancellation_token.reason,
                safe_point="worker_start",
            )
            with self._lock:
                self._futures.pop(job_id, None)
                self._cancel_tokens.pop(job_id, None)
            return
        ctx = JobContext(
            job_id=job_id,
            config_path=config_path,
            shared_defaults_path=shared_defaults_path,
            device=device,
            job_dir=self._job_dir(job_id),
            events_path=self.events_path(job_id),
            card_path=self.card_path(job_id),
            model_path=self.model_path(job_id),
            overrides=overrides,
            cancellation_token=cancellation_token,
            extra={
                # Internal lifecycle ownership, never a production-order option.
                # Epoch checkpoints must survive stage/card/final-state writes.
                "defer_anomaly_checkpoint_cleanup": True,
                "defer_cnn_checkpoint_cleanup": True,
                "production_order": production_order,
                "model_graph": production_order.get("recipe_snapshot"),
                "stage_restore_sources": (
                    [
                        (
                            source_job_id,
                            self._job_dir(source_job_id) / "stages",
                        )
                    ]
                    if source_job_id
                    else []
                ),
                "run_resume_sources": (
                    [
                        (
                            source_job_id,
                            self._job_dir(source_job_id),
                        )
                    ]
                    if source_job_id
                    else []
                ),
            },
        )
        succeeded_persisted = False
        try:
            summary = self._invoke_runner(ctx)
            if cancellation_token.is_requested:
                self._finalize_canceled(
                    job_id,
                    reason=cancellation_token.reason,
                    safe_point="runner_complete",
                )
            else:
                summary, acceptance = self._apply_acceptance(
                    context=ctx,
                    production_order=production_order,
                    summary=summary,
                )
                with self._lock:
                    # cancel() uses this same lock to accept a stop request.
                    # Decide the terminal state atomically; cancellation may
                    # arrive while acceptance is evaluating or writing a card.
                    # Raising here releases the lock before artifact quarantine.
                    cancellation_token.raise_if_requested("acceptance_complete")
                    info = self._jobs[job_id]
                    info.update(
                        status=JobStatus.SUCCEEDED,
                        finished_at=_beijing_now(),
                        summary=summary,
                        acceptance_status=acceptance["status"],
                        acceptance=acceptance,
                    )
                    self._persist(info)
                    succeeded_persisted = True
        except IsolatedRunnerError as exc:
            safe_point = (
                "process_run_timeout"
                if isinstance(exc, IsolatedRunnerTimeoutError)
                else "isolated_runner_failure"
            )
            quarantine = self._quarantine_final_artifacts(
                job_id,
                reason=str(exc),
                safe_point=safe_point,
            )
            with self._lock:
                info = self._jobs[job_id]
                info.update(
                    status=JobStatus.FAILED,
                    finished_at=_beijing_now(),
                    error=f"{type(exc).__name__}: {exc}",
                    artifact_quarantine=quarantine,
                )
                self._persist(info)
        except CancellationRequested as exc:
            self._finalize_canceled(
                job_id,
                reason=exc.reason or cancellation_token.reason,
                safe_point=exc.safe_point,
            )
        except Exception as exc:  # noqa: BLE001 — 任何失败都落库，不让线程静默死掉
            if cancellation_token.is_requested:
                self._finalize_canceled(
                    job_id,
                    reason=cancellation_token.reason,
                    safe_point="runner_exception",
                )
            else:
                with self._lock:
                    info = self._jobs[job_id]
                    info.update(
                        status=JobStatus.FAILED,
                        finished_at=_beijing_now(),
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    self._persist(info)
        finally:
            # Cleanup is outside the failure-to-FAILED transition above. Once
            # SQLite commits success, maintenance errors cannot reverse it.
            if succeeded_persisted:
                self._cleanup_succeeded_deferred_checkpoints(
                    job_id, recipe=production_order.get("recipe_snapshot"),
                )
            with self._lock:
                self._futures.pop(job_id, None)
                self._cancel_tokens.pop(job_id, None)

    def _cleanup_succeeded_deferred_checkpoints(
        self, job_id: str, *, recipe: dict[str, Any] | None,
    ) -> None:
        """Clean only this successful recipe's deferred epochs, never source Runs."""
        try:
            if not isinstance(recipe, dict) or not isinstance(recipe.get("nodes"), list):
                return
            owned_nodes = {
                (node["component"], node["node_id"])
                for node in recipe["nodes"]
                if isinstance(node, dict)
                and isinstance(node.get("component"), str)
                and node["component"] in {"TransformerAnomalyDetector", "CNNFieldEncoder"}
                and isinstance(node.get("node_id"), str) and node["node_id"]
            }
            if not owned_nodes:
                return
            job_root = self._job_dir(job_id).resolve(strict=True)
            if job_root.parent != self.jobs_dir.resolve() or job_root.name != job_id:
                raise ValueError("checkpoint cleanup Run is outside jobs directory")
            root = job_root / "checkpoints" / "in_progress"
            if not root.exists():
                return
            if root.resolve(strict=True) != root or not root.is_dir():
                raise ValueError("checkpoint cleanup directory is not Run-owned")
            manifests = list(root.glob("*-resume.json"))
            for path in manifests:
                try:
                    if path.resolve(strict=True) != path or not path.is_file():
                        raise ValueError("checkpoint cleanup manifest is not Run-owned")
                    manifest = json.loads(path.read_text(encoding="utf-8"))
                    if not isinstance(manifest, dict) or (
                        manifest.get("component"), manifest.get("node_id"),
                    ) not in owned_nodes:
                        continue
                    if (
                        manifest.get("schema_version") != "1.0"
                        or manifest.get("kind") != "in_progress_training"
                        or not isinstance(manifest.get("node_id"), str)
                        or not manifest["node_id"]
                        or not isinstance(manifest.get("execution_fingerprint"), str)
                        or re.fullmatch(r"[0-9a-f]{64}", manifest["execution_fingerprint"]) is None
                    ):
                        raise ValueError("checkpoint cleanup manifest identity is invalid")
                    from dsnnml.training.resume_checkpoint import RunCheckpointStore

                    store = RunCheckpointStore(
                        root,
                        component=manifest["component"],
                        node_id=manifest["node_id"],
                        execution_fingerprint=manifest["execution_fingerprint"],
                        run_id=job_id,
                        checkpoint_index=self._checkpoint_index,
                    )
                    if store.manifest_path != path:
                        raise ValueError("checkpoint cleanup manifest name does not match node")
                    stem = path.name[:-len("-resume.json")]
                    checkpoint_name = manifest.get("checkpoint_file")
                    if not isinstance(checkpoint_name, str) or re.fullmatch(
                        re.escape(stem) + r"-[0-9a-f]{32}\.pt", checkpoint_name
                    ) is None:
                        raise ValueError("checkpoint cleanup filename does not match node")
                    checkpoint_path = root / checkpoint_name
                    if checkpoint_path.resolve() != checkpoint_path:
                        raise ValueError("checkpoint cleanup file is not Run-owned")
                    store.clear()
                except Exception as exc:  # noqa: BLE001 - post-commit maintenance only
                    _LOGGER.warning(
                        "Could not clean deferred checkpoint %s for succeeded Run %s: %s",
                        path, job_id, exc,
                    )
        except Exception as exc:  # noqa: BLE001 - never reverse durable Run success
            _LOGGER.warning(
                "Could not clean deferred checkpoints for succeeded Run %s: %s", job_id, exc,
            )

    def _invoke_runner(self, context: JobContext) -> dict[str, Any]:
        if self._execution_mode == "thread":
            return self._runner(context) or {}
        return self._invoke_isolated_runner(context)

    def _apply_acceptance(
        self,
        *,
        context: JobContext,
        production_order: dict[str, Any],
        summary: dict[str, Any],
    ) -> tuple[dict[str, Any], dict[str, Any]]:
        card: dict[str, Any] = {}
        if context.card_path.exists():
            loaded = json.loads(context.card_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("model card must be a JSON object")
            card = loaded
        acceptance = evaluate_acceptance(
            production_order.get("acceptance_criteria"),
            summary,
            card,
            variable_units=variable_units_from_bindings(
                production_order.get("data_bindings")
            ),
        )
        enriched_summary = dict(summary)
        enriched_summary["acceptance_status"] = acceptance["status"]
        enriched_summary["acceptance"] = acceptance
        if card:
            card["acceptance"] = acceptance
            context.card_path.write_text(
                json.dumps(card, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
        return enriched_summary, acceptance

    def _invoke_isolated_runner(
        self,
        context: JobContext,
    ) -> dict[str, Any]:
        if self._mp_context is None:
            raise IsolatedRunnerError("process context is not configured")
        cancel_event = self._mp_context.Event()
        start_event = self._mp_context.Event()
        result_queue = self._mp_context.Queue(maxsize=1)
        child_context = replace(context, cancellation_token=None)
        process = self._mp_context.Process(
            target=_isolated_runner_entry,
            args=(
                self._runner,
                child_context,
                cancel_event,
                start_event,
                result_queue,
            ),
            name=f"dsnnml-job-{context.job_id}",
            daemon=False,
        )
        started_at = time.monotonic()
        cancel_started_at: float | None = None
        forced_cancel = False
        hard_timeout = False
        windows_job_handle: int | None = None
        containment_error = ""
        try:
            try:
                process.start()
                if os.name == "nt":
                    (
                        windows_job_handle,
                        containment_error,
                    ) = self._create_windows_job(process)
                start_event.set()
            except Exception as exc:
                start_event.set()
                raise IsolatedRunnerError(
                    "failed to start isolated runner: "
                    f"{type(exc).__name__}: {exc}"
                ) from exc
            while process.is_alive():
                now = time.monotonic()
                token = context.cancellation_token
                if token is not None and token.is_requested:
                    cancel_event.set()
                    if cancel_started_at is None:
                        cancel_started_at = now
                    elif (
                        now - cancel_started_at
                        >= self._cancel_grace_seconds
                    ):
                        forced_cancel = True
                        termination = self._terminate_process(
                            process,
                            reason="cancel_grace_exceeded",
                            windows_job_handle=windows_job_handle,
                            containment_error=containment_error,
                        )
                        self._set(
                            context.job_id,
                            process_termination=termination,
                        )
                        break
                if (
                    self._run_timeout_seconds is not None
                    and now - started_at >= self._run_timeout_seconds
                ):
                    hard_timeout = True
                    termination = self._terminate_process(
                        process,
                        reason="run_timeout",
                        windows_job_handle=windows_job_handle,
                        containment_error=containment_error,
                    )
                    self._set(
                        context.job_id,
                        process_termination=termination,
                    )
                    break
                process.join(timeout=0.05)
            process.join(timeout=1.0)
            if process.is_alive():
                termination = self._terminate_process(
                    process,
                    reason="post_run_cleanup",
                    windows_job_handle=windows_job_handle,
                    containment_error=containment_error,
                )
                self._set(
                    context.job_id,
                    process_termination=termination,
                )
            if forced_cancel:
                reason = (
                    context.cancellation_token.reason
                    if context.cancellation_token is not None
                    else ""
                )
                raise CancellationRequested(
                    reason,
                    "process_terminated_after_cancel_grace",
                )
            if hard_timeout:
                raise IsolatedRunnerTimeoutError(
                    "isolated runner exceeded hard timeout of "
                    f"{self._run_timeout_seconds:g} seconds"
                )
            try:
                result = result_queue.get(timeout=1.0)
            except queue.Empty as exc:
                raise IsolatedRunnerError(
                    "isolated runner exited without a result "
                    f"(exitcode={process.exitcode})"
                ) from exc
            status = result.get("status")
            if status == "succeeded":
                summary = result.get("summary")
                if not isinstance(summary, dict):
                    raise IsolatedRunnerError(
                        "isolated runner returned a non-object summary"
                    )
                return summary
            if status == "canceled":
                reason = (
                    context.cancellation_token.reason
                    if context.cancellation_token is not None
                    else str(result.get("reason") or "")
                )
                raise CancellationRequested(
                    reason,
                    str(result.get("safe_point") or "isolated_runner"),
                )
            raise IsolatedRunnerError(
                str(result.get("error") or "isolated runner failed")
            )
        finally:
            if process.is_alive():
                termination = self._terminate_process(
                    process,
                    reason="runner_finalizer",
                    windows_job_handle=windows_job_handle,
                    containment_error=containment_error,
                )
                self._set(
                    context.job_id,
                    process_termination=termination,
                )
            if windows_job_handle is not None:
                self._close_windows_job(windows_job_handle)
            result_queue.close()
            result_queue.join_thread()

    @staticmethod
    def _terminate_process(
        process: Any,
        *,
        reason: str,
        windows_job_handle: int | None = None,
        containment_error: str = "",
    ) -> dict[str, Any]:
        """Terminate an isolated runner tree, with a direct-process fallback."""
        return terminate_process_tree(
            process,
            reason=reason,
            windows_job_handle=windows_job_handle,
            containment_error=containment_error,
            terminate_windows_job=JobManager._terminate_windows_job,
            kill_process_group=os.killpg if os.name == "posix" else None,
        )

    @staticmethod
    def _create_windows_job(process: Any) -> tuple[int | None, str]:
        """Assign a Windows child to a kill-on-close Job Object."""
        return create_windows_job(process)

    @staticmethod
    def _terminate_windows_job(job_handle: int) -> tuple[bool, str]:
        return terminate_windows_job_object(job_handle)

    @staticmethod
    def _close_windows_job(job_handle: int) -> None:
        close_windows_job(job_handle)

    def _finalize_canceled(
        self,
        job_id: str,
        *,
        reason: str,
        safe_point: str,
    ) -> dict[str, Any]:
        quarantine = self._quarantine_final_artifacts(
            job_id,
            reason=reason,
            safe_point=safe_point,
        )
        with self._lock:
            info = self._jobs[job_id]
            info.update(
                status=JobStatus.CANCELED,
                finished_at=_beijing_now(),
                cancel_reason=reason,
                cancel_safe_point=safe_point,
                artifact_quarantine=quarantine,
                error=None,
            )
            self._persist(info)
            result = dict(info)
        self._append_canceled_event(
            job_id,
            reason=reason,
            safe_point=safe_point,
        )
        return result

    def _quarantine_final_artifacts(
        self,
        job_id: str,
        *,
        reason: str,
        safe_point: str,
    ) -> dict[str, Any]:
        job_dir = self._job_dir(job_id)
        quarantine_root = job_dir / "_incomplete"
        artifact_root = quarantine_root / "final-artifacts"
        candidates = (
            Path("card.json"),
            Path("onnx"),
            Path("primary/card.json"),
            Path("primary/onnx"),
            Path("auxiliary/card.json"),
            Path("auxiliary/onnx"),
            Path("bundle"),
            Path("fmu"),
        )
        entries: list[dict[str, Any]] = []
        complete = True
        for relative in candidates:
            source = job_dir / relative
            if not source.exists():
                continue
            destination = artifact_root / relative
            try:
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    raise FileExistsError(
                        f"quarantine destination already exists: {destination}"
                    )
                source.replace(destination)
                entries.append(
                    {
                        "source": relative.as_posix(),
                        "destination": destination.relative_to(
                            job_dir
                        ).as_posix(),
                        "status": "quarantined",
                    }
                )
            except OSError as exc:
                complete = False
                entries.append(
                    {
                        "source": relative.as_posix(),
                        "destination": destination.relative_to(
                            job_dir
                        ).as_posix(),
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
                )
        record = {
            "schema_version": "1.0",
            "quarantined_at": _utc_now(),
            "reason": reason,
            "safe_point": safe_point,
            "complete": complete,
            "entries": entries,
        }
        try:
            self._write_quarantine_manifest(quarantine_root, record)
        except OSError as exc:
            record["complete"] = False
            record["manifest_error"] = f"{type(exc).__name__}: {exc}"
        return record

    @staticmethod
    def _write_quarantine_manifest(
        quarantine_root: Path,
        record: dict[str, Any],
    ) -> None:
        """Atomically persist the audit manifest without owning job state."""
        quarantine_root.mkdir(parents=True, exist_ok=True)
        manifest = quarantine_root / "artifact-quarantine.json"
        temporary = quarantine_root / (
            f".artifact-quarantine-{uuid.uuid4().hex}.tmp"
        )
        try:
            temporary.write_text(
                json.dumps(record, ensure_ascii=False, indent=2),
                encoding="utf-8",
            )
            temporary.replace(manifest)
        except OSError:
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass
            raise

    def _append_canceled_event(
        self,
        job_id: str,
        *,
        reason: str,
        safe_point: str,
    ) -> None:
        path = self.events_path(job_id)
        path.parent.mkdir(parents=True, exist_ok=True)
        record = {
            "event": "run_canceled",
            "ts": _utc_now(),
            "job_id": job_id,
            "subject_id": "",
            "reason": reason,
            "safe_point": safe_point,
        }
        with path.open("a", encoding="utf-8") as stream:
            stream.write(json.dumps(record, ensure_ascii=False) + "\n")

    # ── 查询 ────────────────────────────────────────────────────
    def get(self, job_id: str) -> Optional[dict[str, Any]]:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", job_id):
            return None
        with self._lock:
            if job_id in self._jobs:
                return dict(self._jobs[job_id])
        persisted = self._orders.get_run(job_id)
        if persisted is not None:
            return persisted
        # 兼容控制面启用前遗留、但未被启动迁移读到的状态文件。
        sp = self._status_path(job_id)
        if sp.exists():
            info = json.loads(sp.read_text(encoding="utf-8"))
            self._orders.upsert_run(info)
            return info
        return None

    def list(self) -> list[dict[str, Any]]:
        seen = {
            info["job_id"]: info
            for info in self._orders.list_runs()
            if "job_id" in info
        }
        for sp in self.jobs_dir.glob("*/status.json"):
            try:
                info = json.loads(sp.read_text(encoding="utf-8"))
                if info["job_id"] not in seen:
                    self._orders.upsert_run(info)
                    seen[info["job_id"]] = info
            except (OSError, json.JSONDecodeError, KeyError):
                continue
        with self._lock:
            seen.update({k: dict(v) for k, v in self._jobs.items()})
        return sorted(
            seen.values(),
            key=lambda item: _timestamp_sort_key(item.get("submitted_at")),
        )

    def get_events(self, job_id: str) -> Optional[list[dict[str, Any]]]:
        p = self.events_path(job_id)
        if not p.exists():
            return None
        out: list[dict[str, Any]] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    def get_card(self, job_id: str) -> Optional[dict[str, Any]]:
        p = self.card_path(job_id)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def get_stages(self, job_id: str) -> Optional[list[dict[str, Any]]]:
        if self.get(job_id) is None:
            return None
        return StageManifestStore(self._job_dir(job_id) / "stages").list()

    def get_order(self, order_id: str) -> Optional[dict[str, Any]]:
        record = self._orders.get(order_id)
        if record is not None:
            job_ids = list(record.get("job_ids", []))
            jobs = [job for job_id in job_ids if (job := self.get(job_id)) is not None]
            return {
                "order": record["order"],
                "job": jobs[-1] if jobs else None,
                "jobs": jobs,
                "created_at": record.get("created_at", ""),
                "updated_at": record.get("updated_at", ""),
            }
        # Compatibility with orders created before the independent repository.
        for info in self.list():
            if info.get("order_id") == order_id:
                order = self.order_path(info["job_id"])
                if order.exists():
                    return {
                        "order": json.loads(order.read_text(encoding="utf-8")),
                        "job": info,
                    }
        return None

    def list_orders(self) -> list[dict[str, Any]]:
        orders: list[dict[str, Any]] = []
        for record in self._orders.list():
            order_id = record["order"]["order_id"]
            result = self.get_order(order_id)
            if result is not None:
                orders.append(result)
        return orders

    def shutdown(self, wait: bool = True) -> None:
        if self._execution_mode == "process" and wait:
            with self._lock:
                active = [
                    job_id
                    for job_id, info in self._jobs.items()
                    if info.get("status")
                    in (JobStatus.PENDING, JobStatus.RUNNING)
                ]
            for job_id in active:
                try:
                    self.cancel(job_id, reason="service shutdown")
                except (KeyError, JobNotCancelableError):
                    continue
        self._pool.shutdown(wait=wait)
