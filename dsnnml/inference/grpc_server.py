# dsnnml/inference/grpc_server.py
"""gRPC 服务绑定 —— 把 InferenceEngine 暴露为 InferenceService（Phase 4 对接层）。

薄壳：解包 → 调引擎 → 装包；错误为INVALID_ARGUMENT/NOT_FOUND/FAILED_PRECONDITION。
用法：
    server = create_server(engine, port=50051)
    server.start(); server.wait_for_termination()
"""

from __future__ import annotations

import threading
from concurrent import futures

import grpc
import numpy as np

from . import inference_pb2 as pb
from . import inference_pb2_grpc as pb_grpc
from .engine import EngineCanceledError, EngineConflictError, EngineError, InferenceEngine
from .stateful_transition import TransitionSessions


class InferenceServicer(pb_grpc.InferenceServiceServicer):
    def __init__(self, engine: InferenceEngine, *, checkpoint_store=None):
        self.engine = engine
        self.transitions = TransitionSessions(engine, checkpoint_store=checkpoint_store)

    @staticmethod
    def _transition_model(value):
        return dict(model_id=value.model_id, model_sha256=value.model_sha256,
                    input_names=list(value.input_names), input_units=list(value.input_units),
                    output_names=list(value.output_names), output_units=list(value.output_units))

    def CreateTransition(self, request, context):
        try:
            info = self.transitions.create(self._transition_model(request.high), self._transition_model(request.low),
                dict(t_start=request.window.t_start, t_end=request.window.t_end, smoothness=request.window.smoothness),
                initial_state_policy=request.initial_state_policy)
            return pb.TransitionInfo(**info)
        except (EngineError, ValueError) as exc:
            self._abort(context, exc)

    def GetTransition(self, request, context):
        try:
            return pb.TransitionInfo(**self.transitions.get(request.transition_id))
        except EngineError as exc:
            self._abort(context, exc)

    def StepTransition(self, request, context):
        try:
            if not request.HasField("expected_step") or not request.HasField("time_value"):
                raise EngineError("双轨步号和时间必须显式提供")
            def check():
                if not context.is_active():
                    raise EngineCanceledError("双轨请求已取消，未提交本步状态")
            result = self.transitions.step(request.transition_id, np.asarray(request.inputs, dtype=np.float32),
                time_value=request.time_value, expected_step=request.expected_step, check_cancelled=check)
            def response(value):
                return pb.StepResponse(outputs=value.outputs.tolist(), latency_us=value.latency_us,
                    model_id=value.model_id, model_sha256=value.model_sha256, binding_revision=value.binding_revision)
            return pb.TransitionStepResponse(outputs=result.outputs.tolist(), high=response(result.high),
                low=response(result.low), completed_step=request.expected_step, time_value=request.time_value)
        except EngineError as exc:
            self._abort(context, exc)

    def CloseTransition(self, request, context):
        try:
            self.transitions.close(request.transition_id)
            return pb.Ack(ok=True)
        except EngineError as exc:
            self._abort(context, exc)

    # ── 工具 ─────────────────────────────────────────────────────
    @staticmethod
    def _abort(context, e: Exception):
        code = grpc.StatusCode.NOT_FOUND if "未知" in str(e) else grpc.StatusCode.INVALID_ARGUMENT
        if isinstance(e, EngineConflictError):
            code = grpc.StatusCode.FAILED_PRECONDITION
        if isinstance(e, EngineCanceledError):
            code = grpc.StatusCode.CANCELLED
        context.abort(code, str(e))

    @staticmethod
    def _session_info(s):
        return pb.SessionInfo(session_id=s.session_id, model_id=s.model_id,
                              kind=s.kind, input_dim=s.input_dim, output_dim=s.output_dim,
                              model_sha256=s.model_sha256, binding_revision=s.binding_revision,
                              rollback_model_id=s.rollback_model_id,
                              rollback_model_sha256=s.rollback_model_sha256)

    # ── 模型仓 ───────────────────────────────────────────────────
    def ListModels(self, request, context):
        models = [pb.ModelInfo(model_id=m.model_id, kind=m.kind,
                               input_dim=m.input_dim, output_dim=m.output_dim,
                               model_sha256=m.model_sha256)
                  for m in self.engine.list_models()]
        return pb.ModelList(models=models)

    # ── 会话式 ───────────────────────────────────────────────────
    def CreateSession(self, request, context):
        try:
            s = self.engine.create_session(request.model_id)
        except EngineError as e:
            self._abort(context, e)
        return self._session_info(s)

    def GetSession(self, request, context):
        try:
            return self._session_info(self.engine.session_info(request.session_id))
        except EngineError as e:
            self._abort(context, e)

    def SwitchSession(self, request, context):
        try:
            info = self.engine.switch_session(
                request.session_id, request.target_model_id,
                expected_revision=request.expected_revision,
                expected_model_sha256=request.expected_model_sha256,
                target_model_sha256=request.target_model_sha256,
                state_policy=request.state_policy)
            return self._session_info(info)
        except EngineError as e:
            self._abort(context, e)

    def RollbackSession(self, request, context):
        try:
            info = self.engine.rollback_session(
                request.session_id, expected_revision=request.expected_revision,
                expected_model_sha256=request.expected_model_sha256,
                state_policy=request.state_policy)
            return self._session_info(info)
        except EngineError as e:
            self._abort(context, e)

    def Step(self, request, context):
        try:
            result = self.engine.step_with_identity(
                request.session_id, np.asarray(request.inputs, dtype=np.float32),
                expected_revision=request.expected_revision if request.HasField("expected_revision") else None,
                expected_model_sha256=(request.expected_model_sha256
                    if request.HasField("expected_model_sha256") else None))
        except EngineError as e:
            self._abort(context, e)
        return pb.StepResponse(outputs=result.outputs.tolist(), latency_us=result.latency_us,
                               model_id=result.model_id, model_sha256=result.model_sha256,
                               binding_revision=result.binding_revision)

    def ResetSession(self, request, context):
        try:
            s = self.engine.reset_session(request.session_id)
        except EngineError as e:
            self._abort(context, e)
        return self._session_info(s)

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
                  max_workers: int = 8, *, host: str = "[::]", transition_dir=None) -> grpc.Server:
    """建未启动server；host默认保持全网卡，测试可用127.0.0.1。

    port=0时随机端口，实际端口见server._port；IPv6地址需使用方括号。
    本接口仍为明文监听，host不提供认证或TLS。
    transition_dir显式启用双轨恢复；模型必须已按原ID/摘要登记。
    """
    from .transition_store import TransitionCheckpointStore

    store = TransitionCheckpointStore(transition_dir) if transition_dir is not None else None
    servicer = InferenceServicer(engine, checkpoint_store=store)
    server = grpc.server(futures.ThreadPoolExecutor(max_workers=max_workers))
    pb_grpc.add_InferenceServiceServicer_to_server(servicer, server)
    original_stop = server.stop
    cleanup_done = threading.Event()
    cleanup_lock = threading.Lock()
    cleanup_started = False

    def stop(grace):
        nonlocal cleanup_started
        stopped = original_stop(grace)
        with cleanup_lock:
            if not cleanup_started:
                cleanup_started = True
                def cleanup():
                    try:
                        stopped.wait()
                        servicer.transitions.shutdown()
                    finally:
                        cleanup_done.set()
                threading.Thread(target=cleanup, name="transition-grpc-cleanup", daemon=True).start()
        return cleanup_done

    server.stop = stop
    try:
        bound = server.add_insecure_port(f"{host}:{port}")
        if not bound:
            raise EngineError("gRPC监听端口绑定失败")
    except BaseException:
        server.stop(0).wait(5)
        raise
    server._port = bound                     # 供测试取随机端口
    return server
