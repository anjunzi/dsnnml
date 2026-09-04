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
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).parent.parent))

logging.basicConfig(level=logging.INFO,
                    format="%(asctime)s [%(levelname)s] %(message)s", datefmt="%H:%M:%S")
logger = logging.getLogger("serve_inference")


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", action="append", default=[],
                    help="model_id=onnx_path，可多次")
    ap.add_argument("--port", type=int, default=50051)
    args = ap.parse_args()

    from dsnnml.inference import InferenceEngine
    from dsnnml.inference.grpc_server import create_server

    engine = InferenceEngine()
    for spec in args.model:
        model_id, _, path = spec.partition("=")
        if not path or not Path(path).is_file():
            logger.error("模型无效: %s", spec)
            return 2
        info = engine.register_model(model_id, path)
        logger.info("注册 %-12s kind=%-13s in=%d out=%d",
                    info.model_id, info.kind, info.input_dim, info.output_dim)

    server = create_server(engine, port=args.port)
    server.start()
    logger.info("InferenceService 已启动 :%d（Ctrl+C 停止）", args.port)
    server.wait_for_termination()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
