#!/usr/bin/env python3
# scripts/serve_inference.py
"""Phase 4：启动 gRPC 推理端点（你→Runtime 的在线推理交付）。

从命令行注册若干 ONNX 模型后启动 InferenceService（契约见
`dsnnml/inference/protos/inference.proto`）。示例：

  .venv/Scripts/python.exe scripts/serve_inference.py \
      --model blackbox=path/to/blackbox_step.onnx \
      --model distortion=path/to/reconstruct.onnx \
      --port 50051

Runtime 侧：有状态模型 CreateSession→Step(循环)→CloseSession；无状态模型直接 Predict。
"""

import argparse
import logging
import sqlite3
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("serve_inference")


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[],
                    help="model_id=onnx_path，可多次")
    ap.add_argument("--port", type=int, default=50051)
    ap.add_argument("--host", default="[::]", help="监听地址；本机使用127.0.0.1，不提供认证/TLS")
    ap.add_argument("--registry-dir", help="可选专用模型登记目录；重启校验加载，不恢复会话")
    ap.add_argument("--transition-dir", help="显式双轨状态持久目录；须配registry-dir，恢复活跃双轨，不恢复普通会话")
    args = ap.parse_args(argv)
    if args.transition_dir and not args.registry_dir:
        logger.error("--transition-dir 必须同时配置 --registry-dir")
        return 2
    if args.transition_dir:
        transition_root, model_root = Path(args.transition_dir).resolve(), Path(args.registry_dir).resolve()
        if transition_root == model_root or transition_root in model_root.parents or model_root in transition_root.parents:
            logger.error("模型登记目录和双轨持久目录必须独立，不能相同或互相包含")
            return 2

    from dsnnml.inference import EngineError, InferenceEngine
    from dsnnml.inference.grpc_server import create_server

    try:
        engine = InferenceEngine(registry_dir=args.registry_dir)
        for spec in args.model:
            model_id, _, path = spec.partition("=")
            if not path or not Path(path).is_file():
                logger.error("模型无效: %s", spec)
                return 2
            engine.register_model(model_id, path)
    except EngineError as exc:
        logger.error("推理模型初始化失败: %s", exc)
        return 2
    for info in engine.list_models():
        logger.info("已加载 %-12s kind=%-13s in=%d out=%d sha256=%s",
                    info.model_id, info.kind, info.input_dim, info.output_dim, info.model_sha256)

    try:
        options = {"transition_dir": args.transition_dir} if args.transition_dir else {}
        server = create_server(engine, port=args.port, host=args.host, **options)
    except (ValueError, OSError, sqlite3.Error, RuntimeError) as exc:
        logger.error("推理会话或监听初始化失败: %s", exc)
        return 2
    server.start()
    logger.info("InferenceService 已启动 %s:%d（Ctrl+C 停止）", args.host, server._port)
    try:
        server.wait_for_termination()
    except KeyboardInterrupt:
        pass
    finally:
        server.stop(grace=0).wait(timeout=10)
    return 0


def entrypoint(argv=None) -> int:
    """Standalone CLI only; importing/embedding the SDK changes no host policy."""
    from scripts.grpc_process_policy import configure_standalone_linux_grpc

    try:
        configure_standalone_linux_grpc()
    except ValueError as exc:
        logger.error("%s", exc)
        return 2
    return main(argv)


if __name__ == "__main__":
    raise SystemExit(entrypoint())
