#!/usr/bin/env python3
# scripts/serve.py
"""
启动薄制御面 FastAPI（你 ↔ 后端的 HTTP 入口）。

  .venv/Scripts/python.exe scripts/serve.py
  .venv/Scripts/python.exe scripts/serve.py --port 9000 --jobs-dir D:/dsnnml_jobs
  .venv/Scripts/python.exe scripts/serve.py --execution-mode process \
      --cancel-grace-seconds 30 --run-timeout-seconds 21600

后端用法（真实训练，DefaultJobRunner）：
  POST /production-orders （完整 recipe_snapshot、data_bindings、device）
    → 立即拿到 {job_id, status}
  GET  /jobs/{id}          轮询状态
  GET  /jobs/{id}/logs     SSE 实时追尾训练事件
  GET  /jobs/{id}/card     训练完成后取模型卡片

注意：训练数据通过 ArtifactRef 绑定；服务不接受本地 YAML 配置路径。
本地全链路样例由 scripts/generate_minimal_lstm_dataset.py 生成。
"""

import argparse
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))


def main() -> None:
    ap = argparse.ArgumentParser(description="DSNNML 训练控制面服务")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--jobs-dir", default=None, help="任务产物根目录（缺省用临时目录）")
    ap.add_argument("--max-workers", type=int, default=1, help="并发训练数；默认 1，尊重单 GPU")
    ap.add_argument("--enable-tpe-submission", action="store_true",
                    help="显式启用受控CNN TPE提交/恢复；默认禁用，仅Windows thread执行")
    ap.add_argument("--enable-tpe-seeded-submission", action="store_true",
                    help="独立启用CNN多种子TPE根订单；默认禁用，不开放失败恢复或重启自动续训")
    ap.add_argument("--enable-tpe-seeded-retry", action="store_true",
                    help="独立启用多种子已闭合失败的多代训练/仅交付恢复；默认关闭，不自动重启")
    ap.add_argument("--enable-tpe-multi-submission", action="store_true",
                    help="独立启用CPU/ONNX双目标CNN TPE根订单；默认关闭，不启用恢复")
    ap.add_argument("--enable-tpe-multi-retry", action="store_true",
                    help="独立启用双目标TPE已闭合失败的多代恢复；仅交付不重训，默认关闭、不自动重启")
    ap.add_argument("--tpe-data-root", action="append", default=[],
                    help="维护者批准的既有本地绝对数据目录，可重复；配置目录仅开放数据预检")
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

    enabled_tpe = (args.enable_tpe_submission or args.enable_tpe_seeded_submission or args.enable_tpe_seeded_retry
                   or args.enable_tpe_multi_submission or args.enable_tpe_multi_retry)
    if enabled_tpe and (not args.tpe_data_root or os.name != "nt" or args.execution_mode != "thread"):
        ap.error("TPE提交需要Windows、thread执行模式和至少一个--tpe-data-root")

    import uvicorn

    from dsnnml.service.app import create_app

    app = create_app(
        jobs_dir=args.jobs_dir,
        max_workers=args.max_workers,
        execution_mode=args.execution_mode,
        cancel_grace_seconds=args.cancel_grace_seconds,
        run_timeout_seconds=args.run_timeout_seconds,
        checkpoint_retention_days=args.checkpoint_retention_days,
        checkpoint_retention_per_identity=(args.checkpoint_retention_per_identity),
        tpe_data_roots=args.tpe_data_root,
        tpe_submission_enabled=args.enable_tpe_submission,
        tpe_seeded_submission_enabled=args.enable_tpe_seeded_submission,
        tpe_seeded_retry_enabled=args.enable_tpe_seeded_retry,
        tpe_multi_submission_enabled=args.enable_tpe_multi_submission,
        tpe_multi_retry_enabled=args.enable_tpe_multi_retry,
    )
    uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
