# dsnnml/inference/__init__.py
"""在线推理机制族（Phase 4：你→Runtime 的 gRPC 推理端点）。

  · InferenceEngine —— 传输无关的推理核心：ONNX 模型仓 + 会话式有状态推理（FMU 逐步 h/c
    回灌）+ 无状态批式 predict + 逐会话延迟统计。
  · grpc_server —— gRPC 绑定（protos/inference.proto 为对接契约），复用引擎。

分层：引擎是机制组件（可独立测）；gRPC/REST 只是传输壳。Runtime 侧按 proto 契约调用。
"""

from .cuda_onnx import CudaOnnxSession
from .engine import (
    EngineConflictError,
    EngineError,
    InferenceEngine,
    ModelInfo,
    SessionInfo,
    StepResult,
)

__all__ = ["InferenceEngine", "CudaOnnxSession", "ModelInfo", "SessionInfo", "StepResult", "EngineError", "EngineConflictError"]
