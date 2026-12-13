# dsnnml/service/job_manager.py
"""
JobManager：任务登记簿 + 磁盘持久化 + 后台 worker。

职责边界：只管「受理→排队→执行体→落状态」，不含训练逻辑（在 JobRunner 里）。
每个任务一个目录 jobs_dir/<job_id>/，内含：
    status.json   执行状态副本；查询/重启以仓库Run为准，不扫描文件推断终态
    events.jsonl  TrainingLogger 事件流（由 runner 写）
    card.json     模型卡片（由 runner 写）

并发：ThreadPoolExecutor(max_workers=1) 默认调度串行，尊重单 GPU；Runner 默认在线程中
执行，也可显式使用 spawn 隔离进程以支持取消宽限期后的强制终止和整体硬超时。提交即返回，
训练提交不阻塞HTTP。状态变更加锁保护内存视图。TPE成功保存独立最终快照及
验收卡片，保留阶段文件；读取最终卡片仍须验证成功绑定及交付证据。
"""

from __future__ import annotations

import hashlib
import json
import logging
import multiprocessing
import os
import re
import tempfile
import threading
import time
import typing as _typing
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
from dsnnml.service.compute_device import ComputeDeviceRuntime, ensure_candidate_device
from dsnnml.service.order_repository import (
    OrderConflictError,
    ProductionOrderRepository,
)
from dsnnml.service.process_tree import (
    arm_parent_death_containment,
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
_TPE_CONTRACTS = ("cnn-tpe-order-v1", "cnn-seeded-tpe-order-v1", "cnn-multi-objective-tpe-order-v1")


def _beijing_now() -> str:
    """Return one second-resolution ISO 8601 task timestamp in UTC+08:00."""
    return datetime.now(_BEIJING_TIMEZONE).isoformat(timespec="seconds")


def _utc_now() -> str:
    """Keep event and artifact-audit timestamps on the canonical UTC clock."""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _timestamp_sort_key(value: Any) -> float:
    """Sort ISO 8601 task timestamps by instant."""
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


class ImageRetryUnsupported(JobNotRetryableError):
    code = "IMAGE_RETRY_UNSUPPORTED"

    def __init__(self):
        super().__init__("图像分类未开放失败重试；如需从头训练，可显式调用 POST /jobs/{job_id}/retrain 创建独立 fresh 订单。")


class HpoRecoveryNotReadyError(JobNotRetryableError):
    """HPO source failed read-only recovery admission."""

    code = "HPO_RECOVERY_NOT_READY"


class ControlRecoveryNotReadyError(JobNotRetryableError):
    """Controlled CNN recovery failed current admission checks."""

    code = "CNN_CONTROL_RECOVERY_NOT_READY"


class PODRecoveryNotReadyError(JobNotRetryableError):
    """POD launch ownership, stopped evidence or required fitted stage is invalid."""

    code = "POD_RECOVERY_NOT_READY"


class DMDRecoveryNotReadyError(JobNotRetryableError):
    """DMD completed-stage identity or fitted numerical state is invalid."""

    code = "DMD_RECOVERY_NOT_READY"


class PODProjectionRecoveryNotReadyError(JobNotRetryableError):
    code = "POD_PROJECTION_RECOVERY_NOT_READY"


class PODIdentificationRecoveryNotReadyError(JobNotRetryableError):
    code = "POD_IDENTIFICATION_RECOVERY_NOT_READY"


class ROMRecoveryNotReadyError(JobNotRetryableError):
    """Standalone ROM source has not passed strict completed-stage admission."""

    code = "ROM_RECOVERY_NOT_READY"


class OnnxRecoveryNotReadyError(JobNotRetryableError):
    """Imported CNN source processes lack trustworthy stopped evidence."""

    code = "ONNX_RECOVERY_NOT_READY"


class RecoveryStopUnverifiedError(JobNotRetryableError):
    """Ordinary restart failure is not proof that old execution stopped."""

    code = "RECOVERY_STOP_UNVERIFIED"


class JointCandidateNotAvailableError(JobNotRetryableError):
    """Internal candidate execution must not bypass closed public admission."""

    code = "JOINT_CANDIDATE_NOT_AVAILABLE"


class JobNotCancelableError(ValueError):
    """The run is terminal or is not owned by this service process."""


class IsolatedRunnerError(RuntimeError):
    """The isolated child process failed before returning a valid result."""


class IsolatedRunnerTimeoutError(IsolatedRunnerError):
    """The isolated child exceeded its configured wall-clock timeout."""


MAX_ISOLATED_RESPONSE_BYTES = 16 * 1024 * 1024


def _write_isolated_response(path, request_id, **values):
    raw = json.dumps({"schema_version": "1.0", "request_id": request_id, **values},
                     ensure_ascii=False, allow_nan=False).encode("utf-8")
    if len(raw) > MAX_ISOLATED_RESPONSE_BYTES:
        raise IsolatedRunnerError("isolated runner response exceeds 16 MiB; store large data as artifacts")
    Path(path).write_bytes(raw)


def _isolated_runner_entry(
    runner: JobRunner,
    context: JobContext,
    cancel_event: Any,
    start_event: Any,
    response_path: str,
    request_id: str,
    expected_parent_pid: _typing.Union[int, None] = None,
) -> None:
    """Execute one runner in a spawn-safe child process."""
    isolate_current_process_group()
    child_context = replace(
        context,
        cancellation_token=CancellationToken(event=cancel_event),
    )
    try:
        if expected_parent_pid is not None:
            arm_parent_death_containment(expected_parent_pid)
        start_event.wait()
        summary = runner(child_context) or {}
        _write_isolated_response(response_path, request_id, status="succeeded", summary=summary)
    except CancellationRequested as exc:
        _write_isolated_response(response_path, request_id, status="canceled",
                                 safe_point=exc.safe_point, reason=exc.reason)
    except BaseException as exc:  # noqa: BLE001 - child must report all exits
        _write_isolated_response(response_path, request_id, status="failed",
                                 error=f"{type(exc).__name__}: {exc}")


class JobManager:
    def __init__(
        self,
        jobs_dir: _typing.Union[str, Path],
        runner: _typing.Union[JobRunner, None] = None,
        max_workers: int = 1,
        execution_mode: str = "thread",
        cancel_grace_seconds: float = 30.0,
        run_timeout_seconds: _typing.Union[float, None] = None,
        compute_devices: _typing.Union[ComputeDeviceRuntime, None] = None,
        checkpoint_retention_days: _typing.Union[int, None] = None,
        checkpoint_retention_per_identity: int = 3,
        cnn_control_config=None,
        maintainer_session=None,
        s3_inputs=None,
        s3_outputs=None,
    ):
        if s3_outputs is not None:
            from dsnnml.service.s3_publication_service import S3PublicationService

            if type(s3_outputs) is not S3PublicationService or execution_mode != "thread":
                raise ValueError("publication requires service-owned output configuration and thread manager")
            if s3_inputs is not None:
                s3_outputs.config.require_separate_input(s3_inputs.materializer.store.profile)
        self._s3_outputs = s3_outputs
        if s3_inputs is not None:
            from dsnnml.service.s3_production_inputs import S3ProductionInputs

            if type(s3_inputs) is not S3ProductionInputs or execution_mode != "thread":
                raise ValueError("S3 input admission requires service-owned config and thread manager")
        self._s3_inputs = s3_inputs
        if cnn_control_config is not None:
            from dsnnml.service.cnn_control_config import CNNControlServiceConfig

            if type(cnn_control_config) is not CNNControlServiceConfig:
                raise TypeError("cnn_control_config must be service-owned configuration")
            cnn_control_config.sources()
        self._cnn_control_config = cnn_control_config
        if execution_mode not in {"thread", "process"}:
            raise ValueError("execution_mode must be 'thread' or 'process'")
        if cancel_grace_seconds <= 0:
            raise ValueError("cancel_grace_seconds must be greater than zero")
        if run_timeout_seconds is not None and run_timeout_seconds <= 0:
            raise ValueError("run_timeout_seconds must be greater than zero")
        if execution_mode == "thread" and run_timeout_seconds is not None:
            raise ValueError("run_timeout_seconds requires execution_mode='process'")
        if checkpoint_retention_days is not None and (
            isinstance(checkpoint_retention_days, bool) or checkpoint_retention_days <= 0
        ):
            raise ValueError("checkpoint_retention_days must be greater than zero")
        if (
            isinstance(checkpoint_retention_per_identity, bool)
            or checkpoint_retention_per_identity <= 0
        ):
            raise ValueError("checkpoint_retention_per_identity must be greater than zero")
        self.jobs_dir = Path(jobs_dir)
        from dsnnml.service.maintainer_session import require_session
        require_session(self.jobs_dir, maintainer_session)
        self._maintainer_session = maintainer_session
        self.jobs_dir.mkdir(parents=True, exist_ok=True)
        self._runner: JobRunner = runner or DefaultJobRunner(cnn_control_config=cnn_control_config)
        if maintainer_session is not None:
            from dsnnml.service.ordinary_process_authority import supported_runner
            if not supported_runner(self._runner):
                raise ValueError("managed task store requires the supervised default runner")
        self._pool = ThreadPoolExecutor(max_workers=max_workers)
        self._execution_mode = execution_mode
        self._cancel_grace_seconds = float(cancel_grace_seconds)
        self._run_timeout_seconds = (
            float(run_timeout_seconds) if run_timeout_seconds is not None else None
        )
        self._compute_devices = compute_devices or ComputeDeviceRuntime()
        self._mp_context = (
            multiprocessing.get_context("spawn") if execution_mode == "process" else None
        )
        self._lock = threading.Lock()
        self._order_submit_lock = threading.Lock()
        self._retry_lock = threading.Lock()
        self._jobs: _typing.Dict[str, _typing.Dict[str, Any]] = {}
        self._futures: _typing.Dict[str, Future[Any]] = {}
        self._cancel_tokens: _typing.Dict[str, CancellationToken] = {}
        self._orders = ProductionOrderRepository(self.jobs_dir)
        self._orders.maintainer_session = maintainer_session
        self._checkpoint_index = CheckpointIndex(self.jobs_dir)
        self._checkpoint_index.rebuild()
        self.checkpoint_retention_report = None
        if checkpoint_retention_days is not None:
            protected = {
                str(info["job_id"])
                for info in self._orders.list_runs()
                if info.get("status") in (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.CANCELING)
            }
            self.checkpoint_retention_report = self._checkpoint_index.prune_epochs(
                max_candidates_per_identity=checkpoint_retention_per_identity,
                max_age_days=checkpoint_retention_days,
                protected_job_ids=protected,
            )
        self._recover_orphans()

    def _recover_orphans(self) -> None:
        """标记未接管任务；终态本身不是旧进程已停止的证据。"""
        from copy import deepcopy
        for info in self._orders.list_runs():
            if {"s3_publication", "s3_publication_preparation"}.intersection(info):
                from dsnnml.service.s3_publication_service import close

                if not {"s3_publication_settlement", "s3_publication_preparation_settlement"}.intersection(info):
                    try:
                        close(self, info["job_id"], outcome="canceled" if info.get("status") in {"canceling", "canceled"} else "failed")
                    except (OSError, ValueError):
                        _LOGGER.warning("Could not close publication orphan %s; retaining evidence", info["job_id"], exc_info=True)
                continue  # Never move the original model/card or backfill a training proof.
            if info.get("internal_execution_contract") in _TPE_CONTRACTS:
                from dsnnml.service.tpe_manager import reconcile_unstarted

                reconcile_unstarted(self, info)
                continue
            try:
                from dsnnml.service.anomaly_preview_budget import (
                    reconcile_pending_preview,
                    reconcile_stopped_preview,
                )
                if (reconcile_pending_preview(self._orders, info)
                        or reconcile_stopped_preview(self._orders, self.jobs_dir, info)):
                    continue  # Failed root remains failed; no Run is dispatched.
            except (KeyError, OSError, ValueError, OrderConflictError):
                _LOGGER.warning("Could not reconcile preview for %s; retaining reservation", info["job_id"], exc_info=True)
            expected = deepcopy(info)
            orphan_status = info.get("status")
            canceled_exit_verified = False
            pod_unlaunched_cancellation = False
            if orphan_status in (JobStatus.PENDING, JobStatus.RUNNING, JobStatus.CANCELING,
                                 JobStatus.FAILED, JobStatus.CANCELED):
                try:
                    from dsnnml.service.pod_dispatch_authority import close_unlaunched
                    pod_closed = close_unlaunched(self._orders, info["job_id"], reason="service_restart", observed=expected)
                    if pod_closed is not None:
                        info = deepcopy(pod_closed)
                        expected = deepcopy(pod_closed)
                        if orphan_status in (JobStatus.FAILED, JobStatus.CANCELED):
                            # Retry a previously failed closure, not the work.
                            # Preserve the original terminal status/error/time.
                            self._write_status_snapshot(info)
                    if orphan_status == JobStatus.CANCELING and "pod_dispatch_gate" in info:
                        from dsnnml.service.pod_dispatch_authority import is_closed_unlaunched
                        current = self._orders.get_run_with_order(info["job_id"])
                        if current is not None and current["run"] == expected:
                            pod_unlaunched_cancellation = is_closed_unlaunched(current, self.jobs_dir)
                            canceled_exit_verified = pod_unlaunched_cancellation
                except (OSError, ValueError):
                    _LOGGER.warning("Could not close POD orphan dispatch for %s", info["job_id"], exc_info=True)
            if orphan_status in (
                JobStatus.PENDING,
                JobStatus.RUNNING,
                JobStatus.CANCELING,
            ):
                if orphan_status == JobStatus.CANCELING and not info.get("source_job_id"):
                    try:
                        from dsnnml.service.anomaly_restart_delivery import (
                            inspect_root_cancellation,
                        )
                        cancellation = inspect_root_cancellation(self, expected)
                    except (OSError, ValueError, OrderConflictError):
                        cancellation = None
                    if cancellation is not None:
                        info["anomaly_search_root_cancellation"] = cancellation
                        canceled_exit_verified = True
                if orphan_status == JobStatus.RUNNING:
                    try:
                        from dsnnml.service.anomaly_restart_delivery import reconcile_success
                        recovered = reconcile_success(self, info, finished_at=_beijing_now())
                    except (OSError, ValueError, OrderConflictError):
                        recovered = None
                    if recovered is not None:
                        self._persist_orphan(recovered, expected=recovered)
                        continue
                if info.get("cnn_control_recovery"):
                    from dsnnml.service.cnn_control_dispatch_gate import close_unreserved

                    try:
                        closed = close_unreserved(self._orders, info["job_id"], reason="service_restart", observed=info)
                    except (ValueError, OSError):
                        closed = None
                        logging.getLogger(__name__).warning(
                            "CNN control orphan %s lacks an intact unused gate; retaining fence", info["job_id"], exc_info=True)
                    if closed is not None:
                        reconciled = {**closed, "status": JobStatus.FAILED, "finished_at": _beijing_now(),
                            "error": "服务重启协调：已关闭未使用的受控CNN预算启动许可；未启动训练。"}
                        self._persist_orphan(reconciled, expected=closed)
                        continue
                if info.get("anomaly_search_recovery"):
                    from dsnnml.service.anomaly_search_dispatch import reconcile_unstarted
                    reconciled = reconcile_unstarted(self._orders, info, finished_at=_beijing_now())
                    if reconciled is not None:
                        self._persist_orphan(reconciled, expected=reconciled)
                        continue
                    if info.get("anomaly_search_dispatch", {}).get("state") == "node_started":
                        # A persisted supervisor receipt, not this restart or
                        # the orphan status, proves the owned tree stopped.
                        try:
                            from dsnnml.service.anomaly_preview_budget import settle_recovery_exit
                            settled = info.get("anomaly_search_recovery_settlement", {})
                            cancellation_receipt = self._job_dir(info["job_id"]) / "supervised-anomaly-cancel.json"
                            outcome = "canceled" if settled.get("outcome") == "canceled" or cancellation_receipt.exists() else "failed"
                            settlement = settle_recovery_exit(self._orders, self.jobs_dir, info["job_id"], outcome=outcome)
                            expected["anomaly_search_recovery_settlement"] = settlement
                            info["anomaly_search_recovery_settlement"] = settlement
                            canceled_exit_verified = outcome == "canceled"
                        except Exception:
                            logging.getLogger(__name__).warning(
                                "Transformer orphan %s lacks verified exit settlement; retaining fence",
                                info["job_id"], exc_info=True)
                info["status"] = JobStatus.CANCELED if canceled_exit_verified else JobStatus.FAILED
                info["finished_at"] = _beijing_now()
                info["error"] = None if canceled_exit_verified else "服务重启前被中断（孤儿任务，无 worker 接管）"
                from dsnnml.service.restart_stop_fence import FIELD, uses_dedicated_authority
                record = self._orders.get_run_with_order(info["job_id"])
                if not uses_dedicated_authority((record or {}).get("order") or {}):
                    # A conservative negative fence, NOT a fabricated stop
                    # receipt. Persist atomically with orphan reconciliation.
                    info[FIELD] = {"reason": "service_restart", "observed_status": orphan_status}
                if canceled_exit_verified:
                    info["cancel_safe_point"] = ("service_restart_unlaunched" if pod_unlaunched_cancellation
                                                 else "service_restart_verified_exit")
                try:
                    self._persist_orphan(info, expected=expected,
                        quarantine=(orphan_status == JobStatus.CANCELING or canceled_exit_verified)
                        and "s3_publication_required" not in info)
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
    def _persist(self, info: _typing.Dict[str, Any]) -> None:
        # SQLite owns run state. A missing/unwritable compatibility directory
        # must not prevent admission failures or restart recovery from persisting.
        self._orders.upsert_run(info)
        self._write_status_snapshot(info)

    def _persist_orphan(self, info, *, expected, quarantine=False):
        """Do not overwrite a newer owner observation or quarantine its files."""
        with self._orders._connect() as connection:
            connection.execute("BEGIN IMMEDIATE")
            record = self._orders._run_with_order(connection, info["job_id"])
            if record is None or record["run"] != expected:
                return False
            if quarantine:
                info["artifact_quarantine"] = self._quarantine_final_artifacts(
                    info["job_id"], reason=str(info.get("cancel_reason") or ""),
                    safe_point="service_restart_recovery")
            self._orders._upsert_run(connection, info)
            self._write_status_snapshot(info)
            return True

    def _write_status_snapshot(self, info):
        path = self._status_path(info["job_id"])
        temporary = path.with_name(f".status-{uuid.uuid4().hex}.tmp")
        try:
            path.parent.mkdir(parents=True, exist_ok=True)
            temporary.write_text(json.dumps(info, ensure_ascii=False, indent=2), encoding="utf-8")
            temporary.replace(path)
        except OSError as exc:
            _LOGGER.warning("Could not write run status snapshot %s: %s", path, exc)
            try:
                temporary.unlink(missing_ok=True)
            except OSError:
                pass

    def _set(self, job_id: str, **changes: Any) -> _typing.Dict[str, Any]:
        with self._lock:
            info = self._jobs[job_id]
            info.update(changes)
            self._persist(info)
            return dict(info)

    # ── 提交 ────────────────────────────────────────────────────
    def _control_runtime_available(self):
        return (os.name == "nt" and self._execution_mode == "thread"
                and type(self._runner) is DefaultJobRunner
                and self._runner._enable_node_processes
                and self._runner._cnn_control_config is self._cnn_control_config)

    def cnn_control_capability(self):
        """Runtime discovery only; every request still needs current qualification."""
        available = self._cnn_control_config is not None and self._control_runtime_available()
        if available:
            try:
                self._cnn_control_config.sources()
            except (OSError, ValueError):
                available = False
        return {"contract": "cnn-training-control-v1", "submission_supported": available,
                "component": "CNNFieldEncoder", "devices": ["cpu"], "delivery_formats": ["onnx"],
                "qualification_authority": "service_maintainer", "retry_supported": available,
                "retraining_supported": available,
                "description_zh": "独立CNN学习率控制；支持标记仅表示服务配置及运行模式可用。失败恢复须提供非空幂等键，逐次复验资格、检查点及同根剩余预算；预检不是执行许可。重新训练使用独立Run/预算，不继承权重或进度。"}

    def _check_control_admission(self, order, device):
        if order is not None and "training_control" in order:
            from dsnnml.service.cnn_control_config import inspect_configured_order_control

            inspect_configured_order_control(order, device=device, config=self._cnn_control_config)
            if not self._control_runtime_available():
                raise ValueError("CNN control requires Windows thread manager with configured isolated DefaultJobRunner")

    def _build_submission_info(
        self,
        *,
        device: str,
        job_id: _typing.Union[str, None] = None,
        delivery_options: _typing.Union[_typing.Dict[str, Any], None] = None,
        production_order: _typing.Union[_typing.Dict[str, Any], None] = None,
        lineage: _typing.Union[_typing.Dict[str, Any], None] = None,
    ) -> _typing.Dict[str, Any]:
        """Freeze the complete run snapshot before durable admission."""
        from dsnnml.service.cnn_parallel_admission import validate_parallel_order

        self._check_control_admission(production_order, device)
        if production_order is not None and "training_control" in production_order and lineage:
            raise ValueError("CNN control recovery admission is not enabled")

        validate_parallel_order(production_order, device)
        ensure_candidate_device((production_order or {}).get("recipe_snapshot"), device)
        device = self._compute_devices.resolve(device)
        job_id = job_id or uuid.uuid4().hex[:12]
        self._validate_production_order(production_order)
        return self._new_submission_info(device=device, job_id=job_id, delivery_options=delivery_options,
            production_order=production_order, lineage=lineage)

    def _new_submission_info(self, *, device, job_id, delivery_options, production_order, lineage=None):
        """Common Run fields after the caller's path-specific admission checks."""
        lineage = dict(lineage or {})
        return {
            "job_id": job_id,
            "status": JobStatus.PENDING,
            "subject_id": "",
            "device": device,
            "delivery_options": dict(delivery_options or {}),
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
            "retry_idempotency_key": str(lineage.get("retry_idempotency_key") or ""),
            "retry_request_fingerprint": str(lineage.get("retry_request_fingerprint") or ""),
            "execution_mode": self._execution_mode,
            "cancel_grace_seconds": self._cancel_grace_seconds,
            "run_timeout_seconds": self._run_timeout_seconds,
            "process_termination": {},
        }

    def _enqueue_run(
        self,
        info: _typing.Dict[str, Any],
        production_order: _typing.Union[_typing.Dict[str, Any], None],
        *,
        reserved: bool = False,
    ) -> _typing.Dict[str, Any]:
        """Dispatch an admitted run once; synchronous failures remain retryable."""
        job_id = info["job_id"]
        with self._lock:
            if job_id in self._jobs or (
                not reserved
                and (self._orders.get_run(job_id) is not None or self._status_path(job_id).exists())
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
                    self._run,
                    job_id,
                    info["device"],
                    dict(info["delivery_options"]),
                    dict(production_order or {}),
                    info["source_job_id"],
                    token,
                )
                self._futures[job_id] = future
            except Exception as exc:
                if info.get("internal_execution_contract") in _TPE_CONTRACTS:
                    self._futures.pop(job_id, None)
                    self._cancel_tokens.pop(job_id, None)
                    self._jobs[job_id] = self._orders.get_run(job_id) or info
                    raise  # TPE queue coordination owns any later status change.
                self._close_control_unreserved(job_id, reason="queue_rejected")
                self._close_pod_unlaunched(job_id, reason="queue_rejected")
                if info.get("anomaly_search_recovery"):
                    from dsnnml.service.anomaly_search_dispatch import transition_dispatch
                    transition_dispatch(self._orders, job_id, start=False, reason="queue_rejected")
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

    def cancel(self, job_id: str, *, reason: str = "") -> _typing.Dict[str, Any]:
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
            durable = self._orders.get_run(job_id)
            if durable is not None and "s3_publication" in durable:
                info.clear()
                info.update(durable)
            status = info.get("status")
            if status == JobStatus.CANCELING:
                return dict(info)
            if status not in (JobStatus.PENDING, JobStatus.RUNNING):
                raise JobNotCancelableError(
                    f"only pending or running jobs can be canceled; {job_id} is {status}"
                )
            token = self._cancel_tokens.get(job_id)
            if token is None:
                raise JobNotCancelableError(f"job has no live cancellation token: {job_id}")
            future = self._futures.get(job_id)
            if info.get("internal_execution_contract") in _TPE_CONTRACTS:
                from dsnnml.service.tpe_manager import cancel_owned_locked

                return cancel_owned_locked(self, job_id, token, future, reason)
            token.request(reason)
            immediate = bool(status == JobStatus.PENDING and future is not None and future.cancel())
            if immediate and info.get("anomaly_search_recovery"):
                from dsnnml.service.anomaly_search_dispatch import transition_dispatch
                transition_dispatch(self._orders, job_id, start=False, reason="queued_cancellation")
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

    def validate_storage_read(self, path):
        """Check one read path against the live service identity, not a lease."""
        from dsnnml.inference.storage_scope import ManagedStorageError, require_independent_path

        enrolled_root = None
        if self._maintainer_session is not None:
            self._maintainer_session.require_active()
            enrolled_root = self._maintainer_session.jobs
        try:
            require_independent_path(path, enrolled_root=enrolled_root)
        except ManagedStorageError as exc:
            raise ValueError("维护任务卷或不可核验目录不能作为未登记服务的读取来源；请使用独立副本。") from exc

    def validate_input_storage(self, order):
        """Refuse unregistered data reads; this check does not grant maintenance."""
        from dsnnml.domain.artifacts import ArtifactRef

        if self._maintainer_session is not None:
            self._maintainer_session.require_active(order)
        inputs = list(order.get("data_bindings", {}).values())
        # Candidate evaluation and EWC inputs live in the frozen recipe rather
        # than external graph ports. Check only these explicit artifact roles;
        # arbitrary strings in model parameters are not filesystem references.
        for node in order.get("recipe_snapshot", {}).get("nodes", []):
            incremental = node.get("parameters", {}).get("incremental", {})
            assessment = incremental.get("assessment", {})
            inputs.extend(assessment[role] for role in ("retention_data", "adaptation_data")
                          if role in assessment)
            ewc = incremental.get("ewc", {})
            if "old_training_data" in ewc:
                inputs.append(ewc["old_training_data"])
        for raw in inputs:
            path = ArtifactRef.from_value(raw).local_uri_path()
            if path is not None:
                self.validate_storage_read(path)

    def existing_submission(self, order_id, idempotency_key):
        return self._orders.has_submission(order_id, idempotency_key)

    def _publication_route(self, order, device):
        from types import SimpleNamespace

        outputs = self._s3_outputs.for_order(order) if self._s3_outputs else None
        if (outputs is not None
                and order.get("publication_config_sha256", outputs.config.sha256) == outputs.config.sha256
                and outputs.matches(self, SimpleNamespace(device=device), order)):
            return outputs
        return None

    def publication_available(self, order, device):
        return self._publication_route(order, device) is not None

    def _require_publication_route(self, order, device):
        if order.get("publication_required") and (
                not order.get("publication_config_sha256") or not self.publication_available(order, device)):
            raise ValueError("S3 required publication route missing or changed")

    def submit_production_order(
        self,
        *,
        order: _typing.Dict[str, Any],
        device: str = "cpu",
        delivery_options: _typing.Union[_typing.Dict[str, Any], None] = None,
        idempotency_key: _typing.Union[str, None] = None,
    ) -> _typing.Tuple[_typing.Dict[str, Any], str, bool]:
        """Persist an immutable order and submit its first run atomically.

        The dedicated lock closes the small race between reserving an
        idempotency key and creating the corresponding job.
        """
        from dsnnml.service.cnn_parallel_admission import validate_parallel_order
        from dsnnml.service.s3_production_inputs import verify_s3_order
        self.validate_input_storage(order)
        verify_s3_order(order, device=device, config=self._s3_inputs)
        self._require_publication_route(order, device)
        if self._maintainer_session:
            self._maintainer_session.require_active(order)
        self._check_control_admission(order, device)
        if "training_control" in order and dict(delivery_options or {}) != order.get("delivery_options", {}):
            raise ValueError("CNN control delivery options differ from frozen order")
        nodes = order.get("recipe_snapshot", {}).get("nodes", [])
        if any(node.get("component") == "TransformerAnomalyDetector" and "hpo" in node.get("parameters", {})
               for node in nodes):
            if device != "cpu" or dict(delivery_options or {}) != order.get("delivery_options", {}):
                raise ValueError("Transformer search requires explicit CPU and consistent delivery options")
            return self._submit_anomaly_search(order, idempotency_key=idempotency_key)
        validate_parallel_order(order, device)
        ensure_candidate_device(order.get("recipe_snapshot"), device)
        profile = self._validate_production_order(order)
        from dsnnml.domain.initialization import validate_initialization_device

        validate_initialization_device(profile, order, device)
        device = self._compute_devices.resolve(device)
        normalized_delivery_options = dict(delivery_options or {})
        from dsnnml.service.cnn_temporal_admission import validate_cnn_temporal_order

        validate_cnn_temporal_order(profile, order, device, normalized_delivery_options)
        from dsnnml.service.image_job import validate_image_order

        self._require_image_runtime(profile)
        validate_image_order(profile, order, device, normalized_delivery_options, check_bytes=True)
        fingerprint = self._orders.request_fingerprint(
            order,
            device=device,
            delivery_options=normalized_delivery_options,
        )
        with self._order_submit_lock:
            proposed_job_id = uuid.uuid4().hex[:12]
            initial_run = self._build_submission_info(
                device=device,
                job_id=proposed_job_id,
                delivery_options=normalized_delivery_options,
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
                verify_s3_order(record["order"], device=device, config=self._s3_inputs)
                existing = self.get(job_id)
                if existing is None:
                    raise OrderConflictError(
                        "Order references a missing current Run; historical repair is unsupported"
                    )
                return existing, order_id, True
            from dsnnml.service.pod_dispatch_authority import pending_gate
            pod_gate = pending_gate(initial_run, order, self.jobs_dir)
            if pod_gate is not None:
                initial_run = {**initial_run, "pod_dispatch_gate": pod_gate}
            info = self._enqueue_run(initial_run, order, reserved=True)
            return info, order_id, False

    def validate_production_order_submission(
        self,
        *,
        order: _typing.Dict[str, Any],
        device: str = "cpu",
        delivery_options: _typing.Union[_typing.Dict[str, Any], None] = None,
        idempotency_key: _typing.Union[str, None] = None,
    ) -> _typing.Tuple[Any, str]:
        """Run submission admission checks without reserving or dispatching a Run.

        File-content validation remains the caller's responsibility because it
        returns a richer per-binding report.  This method deliberately stops
        before request fingerprinting, repository access and queue mutation.
        """
        from dsnnml.domain.initialization import validate_initialization_device
        from dsnnml.service.cnn_parallel_admission import validate_parallel_order
        from dsnnml.service.cnn_temporal_admission import validate_cnn_temporal_order
        from dsnnml.service.s3_production_inputs import verify_s3_order
        self.validate_input_storage(order)
        verify_s3_order(order, device=device, config=self._s3_inputs)
        self._require_publication_route(order, device)
        self._check_control_admission(order, device)
        normalized_options = dict(delivery_options or {})
        if "training_control" in order and normalized_options != order.get("delivery_options", {}):
            raise ValueError("CNN control delivery options differ from frozen order")

        nodes = order.get("recipe_snapshot", {}).get("nodes", [])
        anomaly_search = any(
            node.get("component") == "TransformerAnomalyDetector"
            and "hpo" in node.get("parameters", {})
            for node in nodes
        )
        if anomaly_search:
            from dsnnml.service.anomaly_search_lifecycle import require_runtime

            if (
                not isinstance(idempotency_key, str)
                or not idempotency_key.strip()
                or len(idempotency_key) > 128
            ):
                raise ValueError("Transformer search submission requires bounded idempotency key")
            if (
                device != "cpu"
                or order.get("requested_delivery_format") != "onnx"
                or normalized_options
                not in ({}, {"onnx_simplify": True, "fmu_readiness_check": True})
            ):
                raise ValueError(
                    "Transformer search submission requires standalone CPU/ONNX search without delivery overrides"
                )
            require_runtime(self, nodes[0].get("node_id"))

        validate_parallel_order(order, device)
        ensure_candidate_device(order.get("recipe_snapshot"), device)
        profile = self._validate_production_order(order)
        validate_initialization_device(profile, order, device)
        resolved_device = self._compute_devices.resolve(device)
        validate_cnn_temporal_order(profile, order, resolved_device, normalized_options)
        from dsnnml.service.image_job import validate_image_order

        self._require_image_runtime(profile)
        validate_image_order(profile, order, resolved_device, normalized_options)
        return profile, resolved_device

    def _require_image_runtime(self, profile):
        if profile.shape.value == "image_classification_v1" and (
            self._execution_mode != "thread" or type(self._runner) is not DefaultJobRunner
            or not self._runner._enable_node_processes
        ):
            raise ValueError("image classification requires the default manager with isolated node processes")

    def _validate_production_order(self, production_order: _typing.Union[_typing.Dict[str, Any], None]):
        if not production_order:
            raise ValueError("a complete production order is required")
        from dsnnml.domain.cnn_temporal_graph import normalize_cnn_temporal_recipe
        from dsnnml.domain.execution import GraphExecutionProfile
        from dsnnml.domain.initialization import validate_initialization
        from dsnnml.domain.model_graph import ExecutionPlanner, ModelGraph

        graph = ModelGraph.from_dict(normalize_cnn_temporal_recipe(production_order["recipe_snapshot"]))
        profile = GraphExecutionProfile.compile(graph, ExecutionPlanner.build(graph))
        from dsnnml.domain.anomaly_search import require_public_search_ready

        require_public_search_ready(graph)
        from dsnnml.domain.pod_projection_order import validate_pod_projection_order

        validate_pod_projection_order(profile, production_order)
        from dsnnml.domain.pod_identification_order import validate_pod_identification_order

        validate_pod_identification_order(profile, production_order)
        validate_initialization(profile, production_order)
        if production_order.get("initialization_policy") == "import_onnx":
            from dsnnml.service.onnx_initialization_store import inspect_registered_order

            inspect_registered_order(self.jobs_dir, profile, production_order)
        return profile

    def _prepare_retry(
        self,
        source_job_id: str,
        *,
        idempotency_key: _typing.Union[str, None] = None,
        reason: str = "",
        admission_checks: _typing.Union[_typing.Dict[str, Any], None] = None,
        parallel_guards: _typing.Union[list, None] = None,
    ) -> _typing.Tuple[_typing.Dict[str, Any], bool, _typing.Union[_typing.Dict[str, Any], None]]:
        """Read and validate admission state without enqueuing or reserving a run."""
        source = self.get(source_job_id)
        if source is None:
            raise KeyError(source_job_id)
        if source.get("internal_execution_contract") == "cnn-seeded-tpe-order-v1":
            raise JobNotRetryableError("多种子TPE恢复须经专用来源与累计预算准入；通用重试入口尚未开放。")
        if source.get("internal_execution_contract") == "cnn-multi-objective-tpe-order-v1":
            raise JobNotRetryableError("多目标TPE恢复须经专用来源与累计预算准入；通用重试入口不支持该合同。")
        if source.get("status") != JobStatus.FAILED:
            raise JobNotRetryableError(
                "only failed jobs can be retried; "
                f"{source_job_id} is {source.get('status', 'unknown')}"
            )

        from dsnnml.service.joint_candidate_admission import is_joint_order

        authority = self._orders.get_run_with_order(source_job_id)
        if authority is not None:
            try:
                self._require_publication_route(authority["order"], source.get("device", "cpu"))
                self.validate_input_storage(authority["order"])
            except (OSError, ValueError) as exc:
                raise JobNotRetryableError("维护任务卷或不可核验数据来源不能用于恢复；未创建新任务。") from exc
        from dsnnml.domain.image_classification import is_image_order

        if is_image_order((authority or {}).get("order")):
            raise ImageRetryUnsupported()
        if "s3_input_binding" in ((authority or {}).get("order") or {}):
            from dsnnml.service.s3_production_inputs import verify_s3_order

            try:
                source_order = authority["order"]
                if json.loads(self.order_path(source_job_id).read_text(encoding="utf-8")) != source_order:
                    raise ValueError("S3 source Run snapshot changed")
                verify_s3_order(source_order, device=source.get("device", "cpu"), config=self._s3_inputs)
            except (OSError, ValueError, KeyError, TypeError) as exc:
                raise JobNotRetryableError("S3来源、权限或副本复验失败；不创建恢复任务、不重新下载或重训。") from exc
            from dsnnml.service.s3_reduction_recovery import applies as s3_pod
            from dsnnml.service.s3_reduction_recovery import applies_dmd, applies_rom
            from dsnnml.service.s3_reduction_recovery import prepare as prepare_s3_pod

            if applies_rom(source_order):
                try:
                    rom_stage_claim = prepare_s3_pod(source_order, self.jobs_dir, source_job_id)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise ROMRecoveryNotReadyError("S3独立ROM阶段、投影或来源验证失败；不重新降阶，明确从头执行请使用fresh。") from exc
            if applies_dmd(source_order):
                try:
                    dmd_stage_claim = prepare_s3_pod(source_order, self.jobs_dir, source_job_id)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise DMDRecoveryNotReadyError("S3独立DMD未完成阶段或来源校验失败；不重新拟合，明确从头拟合请使用fresh。") from exc
            if s3_pod(source_order):
                try:
                    pod_stage_claim = prepare_s3_pod(source_order, self.jobs_dir, source_job_id)
                except (OSError, ValueError, KeyError, TypeError) as exc:
                    raise PODRecoveryNotReadyError("S3独立POD未完成阶段或来源校验失败；不重新拟合，明确从头拟合请使用fresh。") from exc
        if "training_control" in ((authority or {}).get("order") or {}):
            raise JobNotRetryableError("CNN control recovery admission is not enabled")
        if is_joint_order((authority or {}).get("order"), candidate=True):
            raise JointCandidateNotAvailableError("Joint候选公开提交与重试尚未开放；内部文件检查不授予运行许可。")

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
            retry_identity = f"{source_job_id}\0{idempotency_key}".encode()
            retry_job_id = "retry-" + hashlib.sha256(retry_identity).hexdigest()[:20]
            existing = self.get(retry_job_id)
            if existing is not None:
                if (
                    existing.get("source_job_id") != source_job_id
                    or existing.get("retry_request_fingerprint") != fingerprint
                ):
                    raise OrderConflictError(
                        "idempotency_key was already used for a different retry request"
                    )
                return existing, True, None
        else:
            retry_job_id = uuid.uuid4().hex[:12]

        from dsnnml.service.onnx_process_authority import applies, require_stopped

        order: _typing.Dict[str, Any] = {}
        order_id = str(source.get("order_id") or "")
        if order_id:
            record = self._orders.get(order_id)
            if record is not None:
                order = dict(record["order"])
            else:
                raise FileNotFoundError("Current production order snapshot is missing")

        if applies(order):
            require_stopped(self._orders, source_job_id, order)
            if admission_checks is not None:
                admission_checks["onnx_stopped_lineage"] = True
        from dsnnml.service import ordinary_process_authority as ordinary
        from dsnnml.service.restart_stop_fence import require_unfenced
        guard = require_unfenced(self._orders, source_job_id, order,
            require_authority=ordinary.supported_runner(self._runner) or "s3_input_binding" in order)
        if guard is not None:
            if parallel_guards is not None:
                parallel_guards.append(guard)
            if admission_checks is not None:
                admission_checks["ordinary_recorded_processes_stopped"] = True

        try:
            source_attempt = int(source.get("attempt") or 1)
        except (TypeError, ValueError):
            source_attempt = 1
        info = self._build_submission_info(
            device=str(source.get("device") or "cpu"),
            job_id=retry_job_id,
            delivery_options=dict(source.get("delivery_options") or {}),
            production_order=order or None,
            lineage={
                "source_job_id": source_job_id,
                "root_job_id": (str(source.get("root_job_id") or source_job_id)),
                "attempt": source_attempt + 1,
                "retry_reason": reason,
                "retry_idempotency_key": idempotency_key or "",
                "retry_request_fingerprint": fingerprint,
            },
        )
        from dsnnml.service.cnn_search_admission import inspect_hpo_retry

        if guard is not None and guard.get("ordinary_recovery", {}).get("rbf_stages"):
            info["s3_rbf_stage_claim"] = guard["ordinary_recovery"]["rbf_stages"][0]
            if admission_checks is not None:
                admission_checks["s3_rbf_complete_stage"] = True

        if guard is not None and "temporal_retry_fields" in guard:
            from copy import deepcopy

            from dsnnml.service.s3_temporal_recovery import FIELD as TEMPORAL_FIELD
            from dsnnml.service.s3_temporal_recovery import (
                TRAINING_FIELD as TEMPORAL_TRAINING_FIELD,
            )

            # Service-owned observations, never caller fields. The original
            # reservation transaction and queued dispatch revalidate them.
            fields = guard["temporal_retry_fields"]
            info[TEMPORAL_FIELD] = deepcopy(fields[TEMPORAL_FIELD])
            info[TEMPORAL_TRAINING_FIELD] = deepcopy(fields[TEMPORAL_TRAINING_FIELD])

        if "s3_input_binding" in order and applies_rom(order):
            from dsnnml.service.s3_reduction_recovery import ROM_FIELD

            info[ROM_FIELD] = rom_stage_claim
            if admission_checks is not None:
                admission_checks["s3_rom_complete_stage"] = True

        if "s3_input_binding" in order and applies_dmd(order):
            from dsnnml.service.s3_reduction_recovery import DMD_FIELD

            info[DMD_FIELD] = dmd_stage_claim
            if admission_checks is not None:
                admission_checks["s3_dmd_complete_stage"] = True

        if "s3_input_binding" in order and s3_pod(order):
            from dsnnml.service.s3_reduction_recovery import FIELD as POD_STAGE_CLAIM

            info[POD_STAGE_CLAIM] = pod_stage_claim
            if admission_checks is not None:
                admission_checks["s3_pod_complete_stage"] = True

        try:
            nodes = order.get("recipe_snapshot", {}).get("nodes", [])
            parallel = (len(nodes) == 1 and nodes[0].get("component") == "CNNFieldEncoder"
                and nodes[0].get("parameters", {}).get("hpo", {}).get("workers", 1) == 2)
            if parallel:
                from dsnnml.service.cnn_parallel_recovery import prepare_parallel_retry_admission
                from dsnnml.service.cnn_search_preview import preview_hpo_numerical

                guard = prepare_parallel_retry_admission(self._orders, self.jobs_dir, source_job_id, order)
                hpo = {"sources": guard["sources"], "plan": guard["plan"]}
                preview_hpo_numerical(self._orders, self.jobs_dir, source_job_id, hpo, parallel=True)
                guard["recheck"]()
                if parallel_guards is not None:
                    parallel_guards.append(guard)
            else:
                hpo = inspect_hpo_retry(self._orders, self.jobs_dir, source_job_id, order)
            if hpo is not None and not parallel:
                from dsnnml.service.cnn_search_preview import preview_hpo_numerical

                preview_hpo_numerical(self._orders, self.jobs_dir, source_job_id, hpo)
                if hpo.get('tree_exit_status') == 'observed_empty_linux_subreaper':
                    from dsnnml.service.linux_search_lineage import prepare
                    linux_guard = prepare(self._orders, self.jobs_dir, source_job_id)
                    if parallel_guards is not None:
                        parallel_guards.append(linux_guard)
        except (ValueError, OSError, KeyError, TypeError) as exc:
            raise HpoRecoveryNotReadyError(
                "HPO恢复来源、监督凭据、检查点、数值状态或剩余预算未通过检查；未创建新任务。"
            ) from exc
        if hpo is not None and admission_checks is not None:
            admission_checks.update(hpo_supervised_files=True, hpo_numerical=True)
            if parallel:
                admission_checks["hpo_parallel"] = True
        from dsnnml.service.pod_retry_admission import prepare as prepare_pod_retry

        pod = prepare_pod_retry(self._orders, self.jobs_dir, source_job_id, order)
        if pod is not None:
            if pod["projection_claims"]:
                from dsnnml.service.s3_projection_recovery import FIELD as PROJECTION_STAGE_CLAIM

                info[PROJECTION_STAGE_CLAIM] = pod["projection_claims"][source_job_id]
                if admission_checks is not None:
                    admission_checks["s3_projection_complete_stage"] = True
            if pod["identification_claims"]:
                from dsnnml.service.s3_identification_recovery import (
                    FIELD as IDENTIFICATION_STAGE_CLAIM,
                )

                info[IDENTIFICATION_STAGE_CLAIM] = pod["identification_claims"][source_job_id]
                if admission_checks is not None:
                    admission_checks["s3_identification_complete_stage"] = True
            if parallel_guards is not None:
                parallel_guards.append(pod)
            if admission_checks is not None:
                admission_checks["pod_stopped_lineage"] = True
        return info, False, order

    def retry(self, source_job_id: str, *, idempotency_key: _typing.Union[str, None] = None,
              reason: str = "") -> _typing.Tuple[_typing.Dict[str, Any], bool]:
        """Prepare and enqueue under one lock, preserving idempotent admission."""
        from dsnnml.service.anomaly_preview_process import PreviewOwnershipUnknown

        source = self._orders.get_run_with_order(source_job_id)
        if self._maintainer_session:
            try:
                self._maintainer_session.require_active((source or {}).get("order"))
            except (ValueError, OSError) as exc:
                raise RecoveryStopUnverifiedError("维护者会话不可用；拒绝恢复。") from exc
        if {"s3_publication", "s3_publication_preparation_settlement"}.intersection((source or {}).get("run") or {}):
            route = self._s3_outputs.for_order(source["order"]) if self._s3_outputs else None
            if route is None:
                raise OrderConflictError("publication retry requires the original approved output configuration")
            with self._retry_lock:
                return route.retry(self, source, idempotency_key=idempotency_key, reason=reason)
        if "s3_publication_required" in ((source or {}).get("run") or {}):
            raise OrderConflictError("publication preparation is incomplete; preserve local artifacts, no training fallback")
        if "training_control" in ((source or {}).get("order") or {}):
            try:
                return self._retry_controlled_cnn(source_job_id, idempotency_key=idempotency_key, reason=reason)
            except OrderConflictError:
                raise
            except (ValueError, OSError, TimeoutError, PreviewOwnershipUnknown) as exc:
                raise ControlRecoveryNotReadyError(
                    "受控CNN恢复未通过幂等键、运行配置、来源、资格、检查点或剩余预算检查；未获准派发。") from exc
        nodes = (source or {}).get("order", {}).get("recipe_snapshot", {}).get("nodes", [])
        if len(nodes) == 1 and nodes[0].get("component") == "TransformerAnomalyDetector" and "hpo" in nodes[0].get("parameters", {}):
            try:
                return self._retry_anomaly_search(source_job_id, idempotency_key=idempotency_key, reason=reason)
            except OrderConflictError:
                raise
            except (ValueError, OSError, TimeoutError, PreviewOwnershipUnknown) as exc:
                raise HpoRecoveryNotReadyError(
                    "Transformer搜索恢复未通过运行配置、来源证据、数值检查或剩余预算校验；未获准派发。") from exc
        with self._retry_lock:
            parallel_guards = []
            info, replayed, order = self._prepare_retry(
                source_job_id, idempotency_key=idempotency_key, reason=reason,
                parallel_guards=parallel_guards,
            )
            if replayed:
                return info, True
            from dsnnml.service.cnn_temporal_admission import require_cnn_temporal_retry_checkpoint

            components = {n.get("component") for n in (order or {}).get("recipe_snapshot", {}).get("nodes", [])}
            if components == {"CNNFieldEncoder", "LSTMBlackbox"}:
                try:
                    training = next(n["parameters"] for n in order["recipe_snapshot"]["nodes"]
                                    if n.get("component") == "LSTMBlackbox")
                    require_cnn_temporal_retry_checkpoint(self._job_dir(source_job_id), training=training)
                except ValueError as exc:
                    raise JobNotRetryableError(str(exc)) from exc
            if parallel_guards:
                guard = parallel_guards[0]
                guard["recheck"]()
                info, replayed = self._orders.reserve_retry(source=guard["records"][0], initial_run=info,
                    authority_observations=tuple(guard["records"][1:]), pod_recovery=guard.get("pod_recovery"),
                    ordinary_recovery=guard.get("ordinary_recovery"), linux_search_recovery=guard.get('linux_search_recovery'))
                if replayed:
                    return info, True
                return self._enqueue_run(info, order, reserved=True), False
            return self._enqueue_run(info, order), False

    def validate_retry(self, source_job_id: str, *, idempotency_key: _typing.Union[str, None] = None,
                       reason: str = "") -> _typing.Dict[str, Any]:
        """Read-only admission; HPO numerical inspection runs in a timed process."""
        from dsnnml.service.retry_validation import retry_admission_report

        with self._retry_lock:
            from dsnnml.service.anomaly_retry_report import retry_report
            source = self._orders.get_run_with_order(source_job_id)
            if {"s3_publication", "s3_publication_required"}.intersection((source or {}).get("run", {})):
                from dsnnml.service.s3_publication_service import retry_preview

                run = source["run"]
                return retry_preview(source_job_id, preparation=("s3_publication_preparation_settlement" in run
                                                                 or "s3_publication" not in run))
            if "training_control" in ((source or {}).get("order") or {}):
                from dsnnml.service.cnn_control_lifecycle import report

                return report(self, source_job_id, idempotency_key=idempotency_key, reason=reason)
            search_report = retry_report(self._orders, source_job_id)
            if search_report is not None:
                return search_report
            checks = {}
            return retry_admission_report(
                source_job_id,
                lambda: self._prepare_retry(source_job_id, idempotency_key=idempotency_key,
                                            reason=reason, admission_checks=checks),
                checks=checks,
            )

    def joint_parent_authority_guard(self, parent):
        from dsnnml.service.joint_candidate_admission import joint_parent_authority_guard

        return joint_parent_authority_guard(self._orders, self.jobs_dir, parent, read_guard=self.validate_storage_read)

    def sac_parent_validation(self, job_id):
        """Read-only numerical preview for SAC; None preserves other paths."""
        from dsnnml.service.sac_candidate_api import parent_report

        return parent_report(self._orders, self.jobs_dir, job_id, read_guard=self.validate_storage_read)

    def sac_candidate_validation(self, job_id, request):
        from dsnnml.service.sac_candidate_api import candidate_report
        from dsnnml.service.sac_runtime_preview import (
            probe_sac_spawn_runtime,
            supports_sac_spawn_preview,
        )

        probe = probe_sac_spawn_runtime if supports_sac_spawn_preview(self) else None
        return candidate_report(self._orders, self.jobs_dir, job_id, request, runtime_probe=probe,
                                read_guard=self.validate_storage_read)

    def _inspect_joint_candidate_retry(self, source_job_id):
        """Internal observation only; no registration, queueing or authorization."""
        from dsnnml.service.joint_candidate_admission import inspect_joint_candidate_retry

        with self._retry_lock:
            return inspect_joint_candidate_retry(self._orders, self.jobs_dir, source_job_id,
                                                 read_guard=self.validate_storage_read)

    def _retry_anomaly_search(self, source_job_id, *, idempotency_key, reason=""):
        """Dedicated search lifecycle shared by public retry and internal tests."""
        from dsnnml.service.anomaly_search_lifecycle import retry
        with self._retry_lock:
            return retry(self, source_job_id, idempotency_key=idempotency_key, reason=reason)

    def _retry_controlled_cnn(self, source_job_id, *, idempotency_key, reason=""):
        """Dedicated controlled recovery lifecycle shared with HTTP retry."""
        from dsnnml.service.cnn_control_lifecycle import retry

        with self._retry_lock:
            return retry(self, source_job_id, idempotency_key=idempotency_key, reason=reason)

    def _close_control_unreserved(self, job_id, *, reason):
        """Best effort closure never replaces the original failure or refunds work."""
        try:
            from dsnnml.service.cnn_control_dispatch_gate import close_unreserved

            close_unreserved(self._orders, job_id, reason=reason)
        except Exception:
            logging.getLogger(__name__).exception("CNN control unreserved closure failed for %s", job_id)

    def _close_pod_unlaunched(self, job_id, *, reason):
        try:
            from dsnnml.service.pod_dispatch_authority import close_unlaunched
            close_unlaunched(self._orders, job_id, reason=reason)
        except Exception:
            _LOGGER.exception("POD unlaunched closure failed for %s; retaining unknown state", job_id)

    def _submit_anomaly_search(self, order, *, idempotency_key):
        """Internal new-search admission; public production-order gate stays closed."""
        from dsnnml.service.anomaly_search_lifecycle import submit
        with self._order_submit_lock:
            return submit(self, order, idempotency_key=idempotency_key)

    def _submit_joint_candidate_order(self, order, *, idempotency_key=None):
        """Dedicated HTTP lifecycle; general incremental graph admission stays closed."""
        from dsnnml.service.joint_candidate_lifecycle import submit

        with self._order_submit_lock:
            return submit(self, order, idempotency_key=idempotency_key)

    def _submit_sac_candidate(self, parent_id, request, *, idempotency_key):
        from dsnnml.service.sac_candidate_lifecycle import submit

        with self._retry_lock:
            return submit(self, parent_id, request, idempotency_key=idempotency_key)

    def _retry_sac_candidate(self, source_id, *, idempotency_key, reason=""):
        from dsnnml.service.sac_candidate_lifecycle import retry

        with self._retry_lock:
            return retry(self, source_id, idempotency_key=idempotency_key, reason=reason)

    def _retry_joint_candidate_order(self, source_job_id, *, idempotency_key=None, reason=""):
        from dsnnml.service.joint_candidate_lifecycle import retry

        with self._retry_lock:
            return retry(self, source_job_id, idempotency_key=idempotency_key, reason=reason)

    def _restart_joint_candidate_order(self, source_job_id, body):
        from dsnnml.service.joint_candidate_restart import restart

        with self._order_submit_lock:
            return restart(self, source_job_id, body)

    # ── 后台执行 ────────────────────────────────────────────────
    def _run(
        self,
        job_id: str,
        device: str,
        delivery_options: _typing.Dict[str, Any],
        production_order: _typing.Dict[str, Any],
        source_job_id: str,
        cancellation_token: CancellationToken,
    ) -> None:
        canceled_before_start = False
        registered = self._orders.get_run(job_id)
        if registered and registered.get("internal_execution_contract") in _TPE_CONTRACTS:
            from dsnnml.service.tpe_manager import execute_owned

            execute_owned(self, job_id, cancellation_token)
            return
        with self._lock:
            info = self._jobs[job_id]
            from dsnnml.service.pod_launch_authority import _component as pod_component
            pod_worker = pod_component(production_order) is not None
            if pod_worker:
                from dsnnml.service.pod_dispatch_authority import enter_worker
                entered = enter_worker(self._orders, job_id, start=not cancellation_token.is_requested,
                                       started_at=_beijing_now())
                if entered is None:
                    # A late callback cannot resurrect a closed/terminal Run,
                    # nor alter another invocation that already claimed it.
                    current = self._orders.get_run(job_id)
                    if current and current.get("status") in (JobStatus.FAILED, JobStatus.CANCELED, JobStatus.SUCCEEDED):
                        info.clear()
                        info.update(current)
                        self._futures.pop(job_id, None)
                        self._cancel_tokens.pop(job_id, None)
                    return
                info.update(entered)
            if info.get("anomaly_search_recovery"):
                from dsnnml.service.anomaly_search_dispatch import transition_dispatch
                if not transition_dispatch(self._orders, job_id, start=not cancellation_token.is_requested,
                                           reason="canceled_before_start"):
                    self._futures.pop(job_id, None)
                    self._cancel_tokens.pop(job_id, None)
                    return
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
            if pod_worker:
                self._write_status_snapshot(info)  # enter_worker already committed authority
            else:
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
            device=device,
            job_dir=self._job_dir(job_id),
            events_path=self.events_path(job_id),
            card_path=self.card_path(job_id),
            model_path=self.model_path(job_id),
            delivery_options=delivery_options,
            cancellation_token=cancellation_token,
            extra={
                # Internal lifecycle ownership, never a production-order option.
                # Epoch checkpoints must survive stage/card/final-state writes.
                "defer_anomaly_checkpoint_cleanup": True,
                "s3_pod_stage_claim": info.get("s3_pod_stage_claim"),
                "s3_dmd_stage_claim": info.get("s3_dmd_stage_claim"),
                "s3_rom_stage_claim": info.get("s3_rom_stage_claim"),
                "s3_rbf_stage_claim": info.get("s3_rbf_stage_claim"),
                "s3_projection_stage_claim": info.get("s3_projection_stage_claim"),
                "s3_identification_stage_claim": info.get("s3_identification_stage_claim"),
                "order_repository": self._orders,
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
            # Admission can become stale while queued. Refuse before any
            # dataset verification or executor launch, inside failure closure.
            self.validate_input_storage(production_order)
            from dsnnml.service.s3_production_inputs import verify_s3_order
            self._require_publication_route(production_order, device)
            if "s3_input_binding" in production_order:
                authority = self._orders.get_run_with_order(job_id)
                if authority is None or authority.get("order") != production_order:
                    raise ValueError("S3 queued order differs from its authoritative Run binding")
                verify_s3_order(production_order, device=device, config=self._s3_inputs)
            if info.get("internal_execution_contract") == "joint-candidate-lifecycle-v1":
                from dsnnml.service.joint_candidate_lifecycle import execute

                summary = execute(self, ctx)
            elif info.get("internal_execution_contract") == "sac-candidate-order-v1":
                from dsnnml.service.sac_candidate_lifecycle import execute

                summary = execute(self, ctx)
            else:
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
                route = self._publication_route(production_order, ctx.device)
                if route is not None:
                    route.finish_local(self, ctx, summary, acceptance)
                    return  # Publication owns terminal settlement; keep original checkpoints.
                if production_order.get("publication_required"):
                    raise ValueError("required S3 publication cannot settle locally")
                with self._lock:
                    # cancel() uses this same lock to accept a stop request.
                    # Decide the terminal state atomically; cancellation may
                    # arrive while acceptance is evaluating or writing a card.
                    # Raising here releases the lock before artifact quarantine.
                    cancellation_token.raise_if_requested("acceptance_complete")
                    info = self._jobs[job_id]
                    # Preserve completed computation evidence if the terminal
                    # write fails; failure closure must not discard summaries
                    # used to audit recovery. Only the terminal status waits.
                    info.update(
                        summary=summary,
                        acceptance_status=acceptance["status"],
                        acceptance=acceptance,
                    )
                    completed = dict(info)
                    completed.update(
                        status=JobStatus.SUCCEEDED,
                        finished_at=_beijing_now(),
                    )
                    # Do not publish an in-memory terminal state before its
                    # durable write succeeds. Failure cleanup releases this
                    # lock, so get()/list() may run before FAILED is persisted.
                    self._persist(completed)
                    info.update(completed)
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
            elif {"s3_publication", "s3_publication_preparation"}.intersection(self._orders.get_run(job_id) or {}):
                from dsnnml.service.s3_publication_service import close

                close(self, job_id, outcome="failed")
            else:
                if info.get("anomaly_search_recovery"):
                    # Failures before entering the node executor must also
                    # retire an unused start permission. A node_started gate
                    # is deliberately left fenced without supervisor evidence.
                    try:
                        from dsnnml.service.anomaly_search_dispatch import transition_node_start
                        transition_node_start(self._orders, job_id, start=False)
                    except Exception:
                        logging.getLogger(__name__).exception(
                            "Transformer prelaunch cleanup failed for %s; original error: %s", job_id, exc)
                self._close_control_unreserved(job_id, reason="prelaunch_failed")
                self._close_pod_unlaunched(job_id, reason="prelaunch_failed")
                quarantine = None
                if info.get("internal_execution_contract") == "sac-candidate-order-v1":
                    quarantine = self._quarantine_final_artifacts(job_id, reason=str(exc),
                                                                 safe_point="sac_candidate_failure")
                with self._lock:
                    info = self._jobs[job_id]
                    info.update(
                        status=JobStatus.FAILED,
                        finished_at=_beijing_now(),
                        error=f"{type(exc).__name__}: {exc}",
                    )
                    if quarantine is not None:
                        info["artifact_quarantine"] = quarantine
                    self._persist(info)
        finally:
            # Cleanup is outside the failure-to-FAILED transition above. Once
            # SQLite commits success, maintenance errors cannot reverse it.
            if succeeded_persisted:
                self._cleanup_succeeded_deferred_checkpoints(
                    job_id,
                    recipe=production_order.get("recipe_snapshot"),
                )
            with self._lock:
                self._futures.pop(job_id, None)
                self._cancel_tokens.pop(job_id, None)

    def _cleanup_succeeded_deferred_checkpoints(
        self,
        job_id: str,
        *,
        recipe: _typing.Union[_typing.Dict[str, Any], None],
    ) -> None:
        """Clean only this successful recipe's deferred epochs, never source Runs."""
        try:
            from dsnnml.domain.cnn_temporal_retention import requires_cnn_temporal_retention

            if requires_cnn_temporal_retention(recipe):
                # Skip this deferred cleanup for composite Runs, even if a
                # future worker writes CNN checkpoints in the generic namespace.
                return
            if not isinstance(recipe, dict) or not isinstance(recipe.get("nodes"), list):
                return
            temporal = {node.get("component") for node in recipe["nodes"] if isinstance(node, dict)} == {"PODReducer", "LSTMBlackbox", "PODDecoder"}
            owned_nodes = {
                (node["component"], node["node_id"])
                for node in recipe["nodes"]
                if isinstance(node, dict)
                and isinstance(node.get("component"), str)
                and (node["component"] in {"TransformerAnomalyDetector", "CNNFieldEncoder", "ModalTruncationCompensator"}
                     or (node["component"] == "LSTMBlackbox"
                         and (temporal or {item.get("component") for item in recipe["nodes"]} <= {"LSTMBlackbox", "PINNConstraint"})
                         and type(node.get("parameters", {}).get("checkpoint_interval_batches")) is int
                         and node["parameters"]["checkpoint_interval_batches"] > 0)
                     or node["component"] == "SACAgent"
                     or node["component"] == "GNNTopologyModel"
                     or (node["component"] == "JointTemporalField"
                         and type(node.get("parameters", {}).get("checkpoint_interval_batches")) is int
                         and node["parameters"]["checkpoint_interval_batches"] > 0)
                     or ((node["component"] in {"GNNTopologyModel", "FieldSurrogate"} or (temporal and node["component"] == "LSTMBlackbox"))
                         and isinstance(node.get("parameters"), dict) and "incremental" in node["parameters"]))
                and isinstance(node.get("node_id"), str)
                and node["node_id"]
            }
            if not owned_nodes:
                return
            self.validate_storage_read(self._job_dir(job_id))
            job_root = self._job_dir(job_id).resolve(strict=True)
            if job_root.parent != self.jobs_dir.resolve() or job_root.name != job_id:
                raise ValueError("checkpoint cleanup Run is outside jobs directory")
            # Field candidates use a distinct schema and progress namespace.
            field_candidate = any(component == "FieldSurrogate" for component, _ in owned_nodes)
            root = job_root / "checkpoints" / ("field_candidate_in_progress" if field_candidate else "in_progress")
            if {component for component, _ in owned_nodes} == {"ModalTruncationCompensator"}:
                root = job_root / "modal" / "in_progress"
            self.validate_storage_read(root)
            if not root.exists():
                return
            if root.resolve(strict=True) != root or not root.is_dir():
                raise ValueError("checkpoint cleanup directory is not Run-owned")
            manifests = list(root.glob("*-resume.json"))
            for path in manifests:
                try:
                    self.validate_storage_read(path)
                    if path.resolve(strict=True) != path or not path.is_file():
                        raise ValueError("checkpoint cleanup manifest is not Run-owned")
                    manifest = json.loads(path.read_text(encoding="utf-8"))
                    self.validate_storage_read(path)
                    if (
                        not isinstance(manifest, dict)
                        or (
                            manifest.get("component"),
                            manifest.get("node_id"),
                        )
                        not in owned_nodes
                    ):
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
                    stem = path.name[: -len("-resume.json")]
                    checkpoint_name = manifest.get("checkpoint_file")
                    if (
                        not isinstance(checkpoint_name, str)
                        or re.fullmatch(re.escape(stem) + r"-[0-9a-f]{32}\.pt", checkpoint_name)
                        is None
                    ):
                        raise ValueError("checkpoint cleanup filename does not match node")
                    checkpoint_path = root / checkpoint_name
                    if checkpoint_path.resolve() != checkpoint_path:
                        raise ValueError("checkpoint cleanup file is not Run-owned")
                    store.clear(access_guard=self.validate_storage_read)
                except Exception as exc:  # noqa: BLE001 - post-commit maintenance only
                    _LOGGER.warning(
                        "Could not clean deferred checkpoint %s for succeeded Run %s: %s",
                        path,
                        job_id,
                        exc,
                    )
        except Exception as exc:  # noqa: BLE001 - never reverse durable Run success
            _LOGGER.warning(
                "Could not clean deferred checkpoints for succeeded Run %s: %s",
                job_id,
                exc,
            )

    def _invoke_runner(self, context: JobContext) -> _typing.Dict[str, Any]:
        from dsnnml.service import onnx_process_authority, pod_launch_authority
        from dsnnml.service import ordinary_process_authority as ordinary
        from dsnnml.service.pod_retry_admission import require_dispatch

        require_dispatch(self._orders, self.jobs_dir, context.job_id)
        order = context.extra.get("production_order") or {}
        if self._maintainer_session:
            self._maintainer_session.require_active(order)
        record = self._orders.get_run_with_order(context.job_id)
        source_id = record["run"].get("source_job_id") if record else None
        enrolled = ordinary.supported_runner(self._runner) and record is not None and ordinary.applies(order)
        if source_id:
            from dsnnml.service.restart_stop_fence import require_unfenced
            require_unfenced(self._orders, source_id, order, require_authority=enrolled)
            if enrolled:
                ordinary.require_dispatch(self._orders, context.job_id)
            onnx_process_authority.require_stopped(self._orders, source_id, order)
        ordinary_token = ordinary.begin(self._orders, context.job_id, order, self._execution_mode) if enrolled else None
        if ordinary_token is not None:
            context.extra["ordinary_launch_token"] = ordinary_token
        onnx_token = onnx_process_authority.begin(self._orders, context.job_id, order, self._execution_mode)
        if onnx_token is not None:
            context.extra["onnx_launch_token"] = onnx_token
        token = pod_launch_authority.begin(self._orders, context.job_id,
            context.extra.get("production_order") or {}, context.job_dir, self._execution_mode)
        if token is not None:
            context.extra["pod_launch_token"] = token
        try:
            if self._execution_mode == "thread":
                return self._runner(context) or {}
            return self._invoke_isolated_runner(context)
        finally:
            if ordinary_token is not None:
                ordinary.returned(ordinary_token)
            if onnx_token is not None:
                onnx_process_authority.returned(onnx_token)
            if token is not None:
                pod_launch_authority.returned(token)

    def _apply_acceptance(
        self,
        *,
        context: JobContext,
        production_order: _typing.Dict[str, Any],
        summary: _typing.Dict[str, Any],
    ) -> _typing.Tuple[_typing.Dict[str, Any], _typing.Dict[str, Any]]:
        card: _typing.Dict[str, Any] = {}
        if context.card_path.exists():
            loaded = json.loads(context.card_path.read_text(encoding="utf-8"))
            if not isinstance(loaded, dict):
                raise ValueError("model card must be a JSON object")
            card = loaded
        acceptance = evaluate_acceptance(
            production_order.get("acceptance_criteria", []),
            summary,
            card,
            variable_units=variable_units_from_bindings(production_order.get("data_bindings")),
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
        *,
        runner=None,
    ) -> _typing.Dict[str, Any]:
        if self._mp_context is None:
            raise IsolatedRunnerError("process context is not configured")
        cancel_event = self._mp_context.Event()
        start_event = self._mp_context.Event()
        response_directory = tempfile.TemporaryDirectory(prefix="dsnnml-run-response-")
        response_path = Path(response_directory.name) / "response.json"
        request_id = uuid.uuid4().hex
        child_extra = dict(context.extra)
        if self._maintainer_session is not None:
            # Host session and exclusive OS lock belong only to PID 1. Ordinary
            # workers receive their existing scoped launch token, not this capability.
            child_extra.pop("order_repository", None)
        child_context = replace(context, cancellation_token=None, extra=child_extra)
        nodes = (context.extra.get("model_graph") or {}).get("nodes", [])
        require_containment = (len(nodes) == 1
                               and nodes[0].get("component") in {"PODProjection", "PODIdentification"})
        # Serial CPU search needs both links: service -> Run -> node. Killing
        # a known direct process does not establish Linux tree-stop authority.
        require_containment = require_containment or (
            context.device == "cpu" and len(nodes) == 1
            and nodes[0].get("component") == "CNNFieldEncoder"
            and isinstance(nodes[0].get("parameters", {}).get("hpo"), dict)
            and nodes[0]["parameters"]["hpo"].get("workers", 1) == 1)
        from dsnnml.service import onnx_process_authority
        from dsnnml.service import ordinary_process_authority as ordinary

        onnx_token = context.extra.get("onnx_launch_token")
        ordinary_token = context.extra.get("ordinary_launch_token")
        require_containment = require_containment or onnx_token is not None or ordinary_token is not None
        process = self._mp_context.Process(
            target=_isolated_runner_entry,
            args=(
                self._runner if runner is None else runner,
                child_context,
                cancel_event,
                start_event,
                str(response_path),
                request_id,
            ) + ((os.getpid(),) if require_containment else ()),
            name=f"dsnnml-job-{context.job_id}",
            daemon=False,
        )
        started_at = time.monotonic()
        cancel_started_at: _typing.Union[float, None] = None
        forced_cancel = False
        hard_timeout = False
        windows_job_handle: _typing.Union[int, None] = None
        containment_error = ""
        pod_token = context.extra.get("pod_launch_token")
        pod_gate_release_attempted = False
        try:
            try:
                if pod_token is not None:
                    from dsnnml.service import pod_launch_authority
                    pod_launch_authority.prepare(pod_token, "run")
                if onnx_token is not None:
                    onnx_process_authority.prepare(onnx_token, "run")
                if ordinary_token is not None:
                    ordinary.prepare(ordinary_token, "run")
                process.start()
                if os.name == "nt":
                    (
                        windows_job_handle,
                        containment_error,
                    ) = self._create_windows_job(process)
                    if require_containment and windows_job_handle is None:
                        raise IsolatedRunnerError("Run could not establish parent-death containment")
                if pod_token is not None:
                    pod_launch_authority.bind(pod_token, "run", process.pid)
                if onnx_token is not None:
                    onnx_process_authority.bind(onnx_token, "run", process.pid)
                if ordinary_token is not None:
                    ordinary.bind(ordinary_token, "run", "run", process.pid)
                pod_gate_release_attempted = True
                start_event.set()
            except Exception as exc:
                if not require_containment:
                    start_event.set()
                raise IsolatedRunnerError(
                    f"failed to start isolated runner: {type(exc).__name__}: {exc}"
                ) from exc
            while process.is_alive():
                now = time.monotonic()
                token = context.cancellation_token
                if token is not None and token.is_requested:
                    cancel_event.set()
                    if cancel_started_at is None:
                        cancel_started_at = now
                    elif now - cancel_started_at >= self._cancel_grace_seconds:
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
                if not response_path.is_file():
                    raise FileNotFoundError("isolated runner response missing")
                if response_path.stat().st_size > MAX_ISOLATED_RESPONSE_BYTES:
                    raise IsolatedRunnerError("isolated runner response exceeds 16 MiB")
                with response_path.open("rb") as stream:
                    raw = stream.read(MAX_ISOLATED_RESPONSE_BYTES + 1)
                if len(raw) > MAX_ISOLATED_RESPONSE_BYTES:
                    raise IsolatedRunnerError("isolated runner response exceeds 16 MiB")
            except FileNotFoundError as exc:
                raise IsolatedRunnerError(
                    f"isolated runner exited without a result (exitcode={process.exitcode})"
                ) from exc
            if process.exitcode != 0:
                raise IsolatedRunnerError(f"isolated runner exited abnormally (exitcode={process.exitcode})")
            try:
                result = json.loads(raw)
            except (TypeError, ValueError) as exc:
                raise IsolatedRunnerError("isolated runner returned invalid JSON") from exc
            if (not isinstance(result, dict) or result.get("schema_version") != "1.0"
                    or result.get("request_id") != request_id):
                raise IsolatedRunnerError("isolated runner response identity is invalid")
            status = result.get("status")
            # Preserve a cooperative child's exact safe point. For other
            # responses, the owner cancellation signal wins a response race.
            if status != "canceled" and context.cancellation_token is not None:
                context.cancellation_token.raise_if_requested("isolated_runner_complete")
            if status == "succeeded":
                summary = result.get("summary")
                if not isinstance(summary, dict):
                    raise IsolatedRunnerError("isolated runner returned a non-object summary")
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
            raise IsolatedRunnerError(str(result.get("error") or "isolated runner failed"))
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
            if pod_token is not None and not pod_gate_release_attempted:
                try:
                    pod_launch_authority.abort_before_release(pod_token, "run", process)
                except Exception as evidence_error:
                    _LOGGER.warning("Could not record gated POD Run abort for %s: %s", context.job_id, evidence_error)
            if ordinary_token is not None and process.pid is not None:
                try:
                    ordinary.stopped(ordinary_token, "run", "run", process)
                except Exception as evidence_error:
                    _LOGGER.warning("Ordinary Run stop remains unverified: %s", evidence_error)
            if windows_job_handle is not None:
                self._close_windows_job(windows_job_handle)
            response_directory.cleanup()

    @staticmethod
    def _terminate_process(
        process: Any,
        *,
        reason: str,
        windows_job_handle: _typing.Union[int, None] = None,
        containment_error: str = "",
    ) -> _typing.Dict[str, Any]:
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
    def _create_windows_job(process: Any) -> _typing.Tuple[_typing.Union[int, None], str]:
        """Assign a Windows child to a kill-on-close Job Object."""
        return create_windows_job(process)

    @staticmethod
    def _terminate_windows_job(job_handle: int) -> _typing.Tuple[bool, str]:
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
    ) -> _typing.Dict[str, Any]:
        if {"s3_publication", "s3_publication_preparation"}.intersection(self._orders.get_run(job_id) or {}):
            from dsnnml.service.s3_publication_service import close

            return close(self, job_id, outcome="canceled")
        if self._jobs[job_id].get("anomaly_search_recovery"):
            from dsnnml.service.anomaly_search_dispatch import transition_node_start
            transition_node_start(self._orders, job_id, start=False)
        self._close_control_unreserved(job_id, reason="canceled")
        self._close_pod_unlaunched(job_id, reason="canceled")
        quarantine = {} if "s3_publication_required" in (self._orders.get_run(job_id) or {}) else self._quarantine_final_artifacts(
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
    ) -> _typing.Dict[str, Any]:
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
            Path("sac"),
        )
        entries: _typing.List[_typing.Dict[str, Any]] = []
        complete = True
        for relative in candidates:
            source = job_dir / relative
            if not source.exists():
                continue
            destination = artifact_root / relative
            try:
                destination.parent.mkdir(parents=True, exist_ok=True)
                if destination.exists():
                    raise FileExistsError(f"quarantine destination already exists: {destination}")
                source.replace(destination)
                entries.append(
                    {
                        "source": relative.as_posix(),
                        "destination": destination.relative_to(job_dir).as_posix(),
                        "status": "quarantined",
                    }
                )
            except OSError as exc:
                complete = False
                entries.append(
                    {
                        "source": relative.as_posix(),
                        "destination": destination.relative_to(job_dir).as_posix(),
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
        record: _typing.Dict[str, Any],
    ) -> None:
        """Atomically persist the audit manifest without owning job state."""
        quarantine_root.mkdir(parents=True, exist_ok=True)
        manifest = quarantine_root / "artifact-quarantine.json"
        temporary = quarantine_root / (f".artifact-quarantine-{uuid.uuid4().hex}.tmp")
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
    def get(self, job_id: str) -> Optional[_typing.Dict[str, Any]]:
        if not re.fullmatch(r"[A-Za-z0-9][A-Za-z0-9._-]{0,127}", job_id):
            return None
        with self._lock:
            if job_id in self._jobs:
                if (self._jobs[job_id].get("internal_execution_contract") in _TPE_CONTRACTS
                        or "s3_publication" in self._jobs[job_id] or self._s3_outputs is not None):
                    return self._orders.get_run(job_id)
                return dict(self._jobs[job_id])
        persisted = self._orders.get_run(job_id)
        if persisted is not None:
            return persisted
        return None

    def runtime_observation(self, job_id: str):
        """Separate HTTP projection; never add observations to persisted Runs."""
        from dsnnml.service.tpe_manager import observe_owned_locked

        with self._lock:
            return observe_owned_locked(self, job_id)

    def list(self) -> _typing.List[_typing.Dict[str, Any]]:
        seen = {info["job_id"]: info for info in self._orders.list_runs() if "job_id" in info}
        with self._lock:
            seen.update({k: dict(v) for k, v in self._jobs.items()})
            for job_id, info in self._jobs.items():
                if (info.get("internal_execution_contract") in _TPE_CONTRACTS
                        or "s3_publication" in info or self._s3_outputs is not None):
                    seen[job_id] = self._orders.get_run(job_id) or info
        return sorted(
            seen.values(),
            key=lambda item: _timestamp_sort_key(item.get("submitted_at")),
        )

    def get_events(self, job_id: str) -> Optional[_typing.List[_typing.Dict[str, Any]]]:
        p = self.events_path(job_id)
        if not p.exists():
            return None
        out: _typing.List[_typing.Dict[str, Any]] = []
        for line in p.read_text(encoding="utf-8").splitlines():
            line = line.strip()
            if line:
                out.append(json.loads(line))
        return out

    def get_card(self, job_id: str) -> Optional[_typing.Dict[str, Any]]:
        info = self.get(job_id)
        if info and info.get("internal_execution_contract") in _TPE_CONTRACTS:
            from dsnnml.service.tpe_manager import load_owned_completion

            if info.get("status") != "succeeded":
                return None
            return load_owned_completion(self._orders, self.jobs_dir, job_id)["evidence"]["final_card"]
        p = self.card_path(job_id)
        if not p.exists():
            return None
        return json.loads(p.read_text(encoding="utf-8"))

    def open_verified_tpe_model(self, job_id: str):
        """Return a private verified byte stream; caller must close it."""
        import tempfile

        from dsnnml.service.cnn_search_evidence import _regular_file
        from dsnnml.service.tpe_manager import load_owned_completion

        info = self.get(job_id)
        if (not info or info.get("internal_execution_contract") not in _TPE_CONTRACTS
                or info.get("status") != "succeeded"):
            raise ValueError("verified TPE download requires committed success")
        stream = tempfile.SpooledTemporaryFile(max_size=8 * 1024 * 1024, mode="w+b")
        try:
            digest, size = hashlib.sha256(), 0
            with _regular_file(self.model_path(job_id)).open("rb") as source:
                while True:
                    block = source.read(1024 * 1024)
                    if not block:
                        break
                    size += len(block)
                    if size > 1024 ** 3:
                        raise ValueError("TPE model exceeds publication byte bounds")
                    digest.update(block)
                    stream.write(block)
            completed = load_owned_completion(self._orders, self.jobs_dir, job_id)
            final = completed["run"]
            field = "tpe_publication"
            if final.get("internal_execution_contract") == "cnn-seeded-tpe-order-v1":
                field = "tpe_seed_publication" if final.get("source_job_id") else "tpe_seed_root_publication"
            artifact = final[field]["artifacts"]["model"]
            if (not size or artifact["path"] != "onnx/blackbox_step.onnx"
                    or digest.hexdigest() != artifact["sha256"] or self._orders.get_run(job_id) != final):
                raise ValueError("TPE download bytes differ from committed publication")
            stream.seek(0)
            return stream
        except BaseException:
            stream.close()
            raise

    def validate_checkpoint_files(self, job_id: str) -> _typing.Dict[str, Any]:
        from dsnnml.service.checkpoint_validation import checkpoint_validation_report

        info = self.get(job_id)
        if info is None:
            raise KeyError(job_id)
        record = self._orders.get(info.get("order_id", ""))
        return checkpoint_validation_report(
            info, record["order"] if record else {}, self._job_dir(job_id),
        )

    def inspect_run_references(self, job_id: str) -> _typing.Dict[str, Any]:
        from dsnnml.service.run_references import run_reference_report

        if self.get(job_id) is None:
            raise KeyError(job_id)
        return run_reference_report(job_id, self._orders.db_path)

    def preview_modal_cleanup(self, job_id: str) -> _typing.Dict[str, Any]:
        """Explain modal retention blockers; never enumerate deletion targets."""
        from dsnnml.domain.cleanup_preview import cleanup_preview

        info = self.get(job_id)
        if info is None:
            raise KeyError(job_id)
        record = self._orders.get(info.get("order_id", ""))
        nodes = (record or {}).get("order", {}).get("recipe_snapshot", {}).get("nodes")
        if (not isinstance(nodes, list) or len(nodes) != 1
                or not isinstance(nodes[0], dict)
                or nodes[0].get("component") != "ModalTruncationCompensator"):
            raise ValueError("仅独立模态补偿Run支持此预演。")
        result = cleanup_preview(info, self.validate_checkpoint_files(job_id),
                                 self.inspect_run_references(job_id))
        result["description_zh"] = (
            "模态恢复点只读保留预演：失败Run保留供直接重试；取消Run不可retry。"
            "成功后服务仅尝试清理本Run恢复点，不清来源Run或推理交付。"
            "通用TTL不覆盖modal/in_progress；本接口不清理任何文件。")
        result["blockers"].append({"code": "MODAL_RETENTION_NOT_RELEASED",
            "description_zh": "未定义失败/取消Run的到期释放和引用隔离合同，恢复点默认保留。",
            "scopes": ["modal/in_progress", "source_run", "dataset_artifact"]})
        return result

    def preview_cnn_temporal_cleanup(self, job_id: str) -> _typing.Dict[str, Any]:
        from dsnnml.service.cnn_temporal_cleanup import preview

        if self.get(job_id) is None:
            raise KeyError(job_id)
        return preview(job_id, self._job_dir(job_id), self._orders.db_path)

    def validate_cnn_temporal_artifacts(self, job_id: str) -> _typing.Dict[str, Any]:
        from dsnnml.service.cnn_temporal_artifacts import cnn_temporal_artifact_report

        info = self.get(job_id)
        if info is None:
            raise KeyError(job_id)
        record = self._orders.get(info.get("order_id", ""))
        def source_lookup(source_id):
            source = self.get(source_id)
            saved = self._orders.get(source.get("order_id", "")) if source else None
            return source, saved["order"] if saved else None
        return cnn_temporal_artifact_report(info, record["order"] if record else {}, self._job_dir(job_id), source_lookup)

    def validate_cnn_temporal_semantics(self, job_id: str) -> _typing.Dict[str, Any]:
        from dsnnml.service.cnn_temporal_semantics_process import inspect_run

        return inspect_run(self, job_id)

    def require_order_snapshot(self, job_id: str) -> _typing.Dict[str, Any]:
        """Authoritative immutable source; no fallback to local historical JSON."""
        info = self.get(job_id)
        if info is None:
            raise KeyError(job_id)
        record = self._orders.get(info.get("order_id", ""))
        if record is None:
            raise FileNotFoundError("source production order snapshot is unavailable")
        return record["order"]

    def get_stages(self, job_id: str) -> Optional[_typing.List[_typing.Dict[str, Any]]]:
        if self.get(job_id) is None:
            return None
        return StageManifestStore(self._job_dir(job_id) / "stages").list()

    def get_order(self, order_id: str) -> Optional[_typing.Dict[str, Any]]:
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

    def list_orders(self) -> _typing.List[_typing.Dict[str, Any]]:
        orders: _typing.List[_typing.Dict[str, Any]] = []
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
                    if info.get("status") in (JobStatus.PENDING, JobStatus.RUNNING)
                ]
            for job_id in active:
                try:
                    self.cancel(job_id, reason="service shutdown")
                except (KeyError, JobNotCancelableError):
                    continue
        self._pool.shutdown(wait=wait)
