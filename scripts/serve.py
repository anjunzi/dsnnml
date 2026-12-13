#!/usr/bin/env python3
# scripts/serve.py
"""
启动薄制御面 FastAPI（你 ↔ 后端的 HTTP 入口）。

  .venv38/Scripts/python.exe -m scripts.serve
  .venv38/Scripts/python.exe -m scripts.serve --port 9000 --jobs-dir D:/dsnnml_jobs
  .venv38/Scripts/python.exe -m scripts.serve --execution-mode process \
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
from contextlib import ExitStack
from pathlib import Path

from dsnnml._paths import is_relative_to

sys.path.insert(0, str(Path(__file__).parent.parent))


def main() -> None:
    ap = argparse.ArgumentParser(description="DSNNML 训练控制面服务")
    ap.add_argument("--host", default="0.0.0.0")
    ap.add_argument("--port", type=int, default=8080)
    ap.add_argument("--jobs-dir", default=None, help="任务产物根目录（缺省用临时目录）")
    ap.add_argument("--max-workers", type=int, default=1, help="并发训练数；默认 1，尊重单 GPU")
    ap.add_argument("--s3-config", help="维护者受审S3输入配置；启动只复验已准备副本，不下载")
    ap.add_argument("--s3-config-sha256", help="独立批准的配置文件SHA-256，与--s3-config成对提供")
    ap.add_argument("--s3-backend-secrets", help="受控后端模式：只读凭据文件绝对路径，除健康检查外要求 Bearer；v2 输入、v9 输出支持预置 LSTM、FieldSurrogate、POD/GNN/PODDecoder 的 CPU/CUDA 订单。")
    ap.add_argument("--s3-output-config", help="独立受审S3输出配置；v9 预置多路径 CPU/CUDA；以下仅CPU/fresh/ONNX：v1 单LSTM（预置或受控自定义结构）；v2 固定 FieldSurrogate 或显式 POD/GNNTopologyModel/PODDecoder；显式图可含 固定场PINN；v3 预置同网格 POD/LSTM/PODDecoder（same_grid_temporal_v1）；v4 预置冻结 CNN/LSTM；v5 自定义Conv1d/2d/3d冻结CNN＋预置LSTM（custom_cnn_preset_lstm）；v6 预置/自定义冻结CNN＋保存LSTM组件定义（cnn_saved_lstm）；v7 预置POD＋保存GNN组件定义＋原PODDecoder（graph_saved_gnn，可选固定场PINN）；v8 派生POD组件定义＋保存GNN组件定义＋原PODDecoder（graph_derived_pod，固定或自动选阶，可选固定场PINN）；默认关闭；不含微调、其它组合或GPU")
    ap.add_argument("--s3-output-config-sha256", help="独立批准的输出配置SHA-256；不接受HTTP提供目标或凭据")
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

    if bool(args.s3_config) != bool(args.s3_config_sha256):
        ap.error("--s3-config与--s3-config-sha256必须同时提供")
    if bool(args.s3_output_config) != bool(args.s3_output_config_sha256):
        ap.error("S3_OUTPUT：--s3-output-config与--s3-output-config-sha256必须同时提供")
    backend = None
    if args.s3_backend_secrets:
        from scripts.s3_backend import backend_only, load_backend_secrets, writer_provider

        if not args.s3_config or args.host not in {"127.0.0.1", "0.0.0.0"} or args.max_workers != 1:
            ap.error("S3 backend requires input config, approved bind address and one worker")
        try:
            backend = load_backend_secrets(args.s3_backend_secrets, output=bool(args.s3_output_config))
        except (OSError, ValueError, TypeError, RecursionError):
            ap.error("S3 backend credential file rejected")
    if (args.s3_config or args.s3_output_config) and ((backend is None and args.host != "127.0.0.1") or args.execution_mode != "thread"
                          or not args.jobs_dir or not Path(args.jobs_dir).is_absolute()):
        ap.error("S3首版启动入口要求--host 127.0.0.1、thread和绝对--jobs-dir；不提供用户鉴权")

    enabled_tpe = (args.enable_tpe_submission or args.enable_tpe_seeded_submission or args.enable_tpe_seeded_retry
                   or args.enable_tpe_multi_submission or args.enable_tpe_multi_retry)
    if enabled_tpe and (not args.tpe_data_root or os.name != "nt" or args.execution_mode != "thread"):
        ap.error("TPE提交需要Windows、thread执行模式和至少一个--tpe-data-root")

    with ExitStack() as resources:
        s3_inputs = None
        s3_outputs = None
        if args.s3_config:
            from dsnnml.service.s3_service_config import S3ConfigurationError, load_s3_config
            from scripts.s3_inputs import environment_credentials

            try:
                config = load_s3_config(args.s3_config, sha256=args.s3_config_sha256)
                jobs, cache = Path(args.jobs_dir).resolve(), config.cache_root.resolve()
                if is_relative_to(jobs, cache) or is_relative_to(cache, jobs):
                    raise S3ConfigurationError("task storage and private cache must be separate")
                s3_inputs = resources.enter_context(config.open_inputs(**(
                    backend["reader"] if backend else environment_credentials())))
            except S3ConfigurationError:
                ap.error("S3_INPUT_CONFIG_REJECTED：配置或已准备来源复验失败；不下载、不降级")
            import onnx  # noqa: F401 -- qualified native order for the new S3 entry

        if args.s3_output_config:
            from dsnnml.service.s3_artifact_store import S3RemoteArtifactStore
            from dsnnml.service.s3_publication_config import load_publication_config
            from dsnnml.service.s3_publication_service import S3PublicationService

            try:
                output_config = load_publication_config(args.s3_output_config, sha256=args.s3_output_config_sha256)
                if s3_inputs is not None:
                    output_config.require_separate_input(s3_inputs.materializer.store.profile)
                writer = backend["writer"] if backend else dict(
                    access_key=os.environ.get("DSNNML_S3_OUTPUT_ACCESS_KEY", ""),
                    secret_key=os.environ.get("DSNNML_S3_OUTPUT_SECRET_KEY", ""),
                    session_token=os.environ.get("DSNNML_S3_OUTPUT_SESSION_TOKEN"))
                output_store = resources.enter_context(S3RemoteArtifactStore.connect(output_config.profile, **writer))
                provider = writer_provider(args.s3_backend_secrets, backend) if backend and output_config.components else None
                s3_outputs = S3PublicationService(output_config, output_store, writer_credentials=provider)
            except Exception:
                ap.error("S3_OUTPUT_CONFIG_REJECTED：输出配置或独立凭据不可用；不复用输入权限、不降级")
            import onnx  # noqa: F401 -- preserve qualified ONNX-before-torch startup order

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
            s3_inputs=s3_inputs,
            s3_outputs=s3_outputs,
        )
        if backend:
            app = backend_only(app, backend["api_token"])
        uvicorn.run(app, host=args.host, port=args.port, log_level=args.log_level)


if __name__ == "__main__":
    main()
