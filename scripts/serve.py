#!/usr/bin/env python3
# scripts/serve.py
"""
启动薄制御面 FastAPI（你 ↔ 后端的 HTTP 入口）。

  .venv/Scripts/python.exe scripts/serve.py
  .venv/Scripts/python.exe scripts/serve.py --port 9000 --jobs-dir D:/dsnnml_jobs
  .venv/Scripts/python.exe scripts/serve.py --execution-mode process \
      --cancel-grace-seconds 30 --run-timeout-seconds 21600

后端用法（真实训练，DefaultJobRunner）：
  POST /jobs {"config_path": ".../aero_performance.yaml", "device": "cpu"}
    → 立即拿到 {job_id, status}
  GET  /jobs/{id}          轮询状态
  GET  /jobs/{id}/logs     SSE 实时追尾训练事件
  GET  /jobs/{id}/card     训练完成后取模型卡片

注意：DefaultJobRunner 走真实 Parquet 链路，需 reader.source_path 指向真实数据；
若要本地体验全链路，可先用 scripts/train_from_parquet.py 造一份合成 Parquet。
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def main() -> None:
    ap = argparse.ArgumentParser(description="DSNNML 训练控制面服务")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--jobs-dir", default=None, help="任务产物根目录（缺省用临时目录）")
    ap.add_argument("--max-workers", type=int, default=1,
                    help="并发训练数；默认 1，尊重单 GPU")
    ap.add_argument(
        "--execution-mode",
        choices=("thread", "process"),
        default="thread",
        help="Runner 执行模式；process 支持硬超时和强制终止",
    )
    ap.add_argument(
        "--cancel-grace-seconds",
        type=float,
        default=30.0,
        help="process 模式取消后的协作退出宽限期",
    )
    ap.add_argument(
        "--run-timeout-seconds",
        type=float,
        default=None,
        help="process 模式单次运行硬超时；缺省不限制",
    )
    ap.add_argument(
        "--checkpoint-retention-days",
        type=int,
        default=None,
        help="启动时清理超期 epoch 断点；缺省禁用自动删除",
    )
    ap.add_argument(
        "--checkpoint-retention-per-identity",
        type=int,
        default=3,
        help="每个精确训练身份至少保留的 epoch 候选数",
    )
    ap.add_argument(
        "--log-level",
        choices=("critical", "error", "warning", "info", "debug", "trace"),
        default="info",
        help="Uvicorn log level; production defaults to info.",
    )
    args = ap.parse_args()

    import uvicorn

    from dsnnml.service.app import create_app

    app = create_app(
        jobs_dir=args.jobs_dir,
        max_workers=args.max_workers,
        execution_mode=args.execution_mode,
        cancel_grace_seconds=args.cancel_grace_seconds,
        run_timeout_seconds=args.run_timeout_seconds,
        checkpoint_retention_days=args.checkpoint_retention_days,
        checkpoint_retention_per_identity=(
            args.checkpoint_retention_per_identity
        ),
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
