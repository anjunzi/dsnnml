# dsnnml/training/logger.py
"""
训练日志（JSONL 事件流）。

对外接口契约（你 → 后端）：训练过程以一行一个 JSON 对象的 JSONL 写出，
后端逐行 tail 解析即可还原训练曲线和最终状态，无需等训练结束。

事件类型（每行的 "event" 字段）：
  run_start  —— 任务开始：job_id / subject_id / 超参 / 参数量 / 输出变量；
                可含 resumed_from_epoch / resume_status / resume_source_job_id
  epoch      —— 每轮一条：epoch / train_loss / val_loss / val_r2 / val_rmse / lr
  run_end    —— 任务结束：best_epoch / best_val_loss / stopped_early / duration_sec

所有时间戳为 UTC ISO-8601（带 Z 后缀），便于跨时区对齐。

用法：
    with TrainingLogger("logs/job_42.jsonl", job_id="job_42",
                        subject_id="aero_performance") as log:
        log.run_start(epochs=100, lr=3e-4, device="cpu",
                      num_params=123456, output_variables=["F","SFC","T4"])
        for rec in history:
            log.epoch(rec)
        log.run_end(best_epoch=37, best_val_loss=1.2e-3, stopped_early=True)
"""

from __future__ import annotations

import json
import time
import typing as _typing
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, TextIO

from dsnnml._paths import io_path


def _utc_now() -> str:
    """UTC ISO-8601 时间戳（秒级精度，Z 后缀）。"""
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class TrainingLogger:
    """
    JSONL 训练事件写入器。

    每个 emit() 立即 flush，保证后端能实时 tail（崩溃也不丢已写事件）。
    可作为上下文管理器使用，退出时自动关闭文件句柄。
    """

    def __init__(
        self,
        path: _typing.Union[str, Path],
        job_id: str = "",
        subject_id: str = "",
        context: _typing.Union[_typing.Dict[str, Any], None] = None,
        mode: str = "w",
    ):
        self.path = Path(path)
        self.job_id = job_id
        self.subject_id = subject_id
        self.context = dict(context or {})
        io_path(self.path.parent).mkdir(parents=True, exist_ok=True)
        self._fh: TextIO = io_path(self.path).open(mode, encoding="utf-8")
        self._start_perf: _typing.Union[float, None] = None

    # ── 底层写入 ─────────────────────────────────────────────────

    def _emit(self, event: str, payload: _typing.Dict[str, Any]) -> None:
        record = {
            "event": event,
            "ts": _utc_now(),
            "job_id": self.job_id,
            "subject_id": self.subject_id,
            **self.context,
            **payload,
        }
        self._fh.write(json.dumps(record, ensure_ascii=False) + "\n")
        self._fh.flush()

    # ── 三类事件 ─────────────────────────────────────────────────

    def run_start(
        self,
        epochs: int,
        lr: float,
        device: str,
        num_params: int,
        output_variables: _typing.List[str],
        **extra: Any,
    ) -> None:
        self._start_perf = time.perf_counter()
        self._emit("run_start", {
            "epochs": epochs,
            "lr": lr,
            "device": device,
            "num_params": num_params,
            "output_variables": list(output_variables),
            **extra,
        })

    def epoch(self, record: _typing.Dict[str, Any]) -> None:
        """
        写一条 epoch 事件。record 至少含 epoch；其余字段（train_loss/val_loss/
        val_r2/val_rmse/lr）透传，与 Trainer.history 的记录结构一致。
        """
        self._emit("epoch", dict(record))

    def stage_start(self, stage_id: str, node_id: str, component: str) -> None:
        self._emit(
            "stage_start",
            {
                "stage_id": stage_id,
                "node_id": node_id,
                "component": component,
            },
        )

    def search_progress(self, status: str, **payload: Any) -> None:
        """Search progress is not a completed graph stage or training epoch."""
        if status not in {"start", "trial_completed", "trial_reused", "trial_resumed", "completed"}:
            raise ValueError("unknown search progress status")
        self._emit("hpo_" + status, payload)

    def stage_end(
        self,
        stage_id: str,
        node_id: str,
        component: str,
        *,
        status: str = "succeeded",
        **metrics: Any,
    ) -> None:
        self._emit(
            "stage_end",
            {
                "stage_id": stage_id,
                "node_id": node_id,
                "component": component,
                "status": status,
                **metrics,
            },
        )

    def run_end(
        self,
        best_epoch: int,
        best_val_loss: float,
        stopped_early: bool = False,
        **extra: Any,
    ) -> None:
        duration = (
            time.perf_counter() - self._start_perf
            if self._start_perf is not None else None
        )
        self._emit("run_end", {
            "best_epoch": best_epoch,
            "best_val_loss": best_val_loss,
            "stopped_early": stopped_early,
            "duration_sec": round(duration, 3) if duration is not None else None,
            **extra,
        })

    # ── 资源管理 ─────────────────────────────────────────────────

    def close(self) -> None:
        if not self._fh.closed:
            self._fh.close()

    def __enter__(self) -> TrainingLogger:
        return self

    def __exit__(self, *exc) -> None:
        self.close()
