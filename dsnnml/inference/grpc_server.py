# dsnnml/inference/grpc_server.py
"""gRPC 服务绑定 —— 把 InferenceEngine 暴露为 InferenceService（Phase 4 对接层）。

薄壳：每个 RPC 只做「解包 → 调引擎 → 装包」；引擎错误映射为 INVALID_ARGUMENT/NOT_FOUND。
用法：
    server = create_server(engine, port=50051)
    server.start(); server.wait_for_termination()
"""

from __future__ import annotations

from concurrent import futures

import grpc
import numpy as np

from . import inference_pb2 as pb
from . import inference_pb2_grpc as pb_grpc
from .engine import EngineError, InferenceEngine


class InferenceServicer(pb_grpc.InferenceServiceServicer):
    def __init__(self, engine: InferenceEngine):
        self.engine = engine

    # ── 工具 ─────────────────────────────────────────────────────
    @staticmethod
    def _abort(context, e: Exception):
        code = grpc.StatusCode.NOT_FOUND if "未知" in str(e) else grpc.StatusCode.INVALID_ARGUMENT
        context.abort(code, str(e))

    # ── 模型仓 ───────────────────────────────────────────────────
    def ListModels(self, request, context):
        models = [pb.ModelInfo(model_id=m.model_id, kind=m.kind,
                               input_dim=m.input_dim, output_dim=m.output_dim)
                  for m in self.engine.list_models()]
        return pb.ModelList(models=models)

    # ── 会话式 ───────────────────────────────────────────────────
    def CreateSession(self, request, context):
        try:
            s = self.engine.create_session(request.model_id)
        except EngineError as e:
            self._abort(context, e)
        return pb.SessionInfo(session_id=s.session_id, model_id=s.model_id,
                              kind=s.kind, input_dim=s.input_dim, output_dim=s.output_dim)

    def Step(self, request, context):
        try:
            y, lat = self.engine.step(request.session_id,
                                      np.asarray(request.inputs, dtype=np.float32))
        except EngineError as e:
            self._abort(context, e)
        return pb.StepResponse(outputs=y.tolist(), latency_us=lat)

    def ResetSession(self, request, context):
        try:
            s = self.engine.reset_session(request.session_id)
        except EngineError as e:
            self._abort(context, e)
        return pb.SessionInfo(session_id=s.session_id, model_id=s.model_id,
                              kind=s.kind, input_dim=s.input_dim, output_dim=s.output_dim)

    def CloseSession(self, request, context):
        self.engine.close_session(request.session_id)
        return pb.Ack(ok=True)

    def GetStats(self, request, context):
        try:
            st = self.engine.session_stats(request.session_id)
        except EngineError as e:
            self._abort(context, e)
        return pb.SessionStats(count=st["count"], p50_us=st["p50_us"],
                               p95_us=st["p95_us"], p99_us=st["p99_us"])

    # ── 无状态批式 ───────────────────────────────────────────────
    def Predict(self, request, context):
        batch = max(1, request.batch)
        try:
            x = np.asarray(request.inputs, dtype=np.float32).reshape(batch, -1)
            y, lat = self.engine.predict(request.model_id, x)
        except (EngineError, ValueError) as e:
            self._abort(context, e)
        return pb.PredictResponse(outputs=y.reshape(-1).tolist(),
                                  batch=y.shape[0], latency_us=lat)


def create_server(engine: InferenceEngine, port: int = 50051,
                  max_workers: int = 8) -> grpc.Server:
    """建 gRPC server（未启动）。port=0 时随机端口，实际端口见返回值 server._port。"""
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    pb_grpc.add_InferenceServiceServicer_to_server(InferenceServicer(engine), server)
    bound = server.add_insecure_port(f"[::]:{port}")
    server._port = bound                     # 供测试取随机端口
    return server
