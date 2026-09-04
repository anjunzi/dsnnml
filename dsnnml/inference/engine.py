# dsnnml/inference/engine.py
"""推理引擎 —— 传输无关的在线推理核心（Phase 4）。

职责（机制组件，不含任何网络传输）：
  · 模型仓：注册 ONNX 模型，按 I/O 签名自动识别两类：
      stateful_step —— 黑匣/三维代理 step 模型（x_t + h_i/c_i → y_t + h/c，FMU 逐步）
      stateless     —— 无状态代理（单输入 cond → field，如 GNN reconstruct）
  · 会话：有状态模型每客户端一个会话，引擎**代管 h/c 状态**（Runtime 只发 x_t 收 y_t，
    不用搬状态张量——这是 gRPC 端点相对 FMU 内联的接口简化）；reset 归零重新开始。
  · 统计：逐会话延迟 p50/p95/p99（对齐 FMU 就绪性自检口径）。

线程安全：会话操作加锁（gRPC 服务多线程并发）。
"""

from __future__ import annotations

import threading
import time
import uuid
from dataclasses import dataclass, field

import numpy as np


class EngineError(ValueError):
    """推理引擎错误（未知模型/会话、维度不符等）。"""


@dataclass
class ModelInfo:
    model_id: str
    kind: str                                # "stateful_step" | "stateless"
    input_dim: int
    output_dim: int
    state_names: list[str] = field(default_factory=list)   # 有状态：h_0,c_0,…


@dataclass
class SessionInfo:
    session_id: str
    model_id: str
    kind: str
    input_dim: int
    output_dim: int


class _Session:
    def __init__(self, info: SessionInfo, states: dict[str, np.ndarray]):
        self.info = info
        self.states = states                 # 有状态模型的 h/c 当前值（无状态为空 dict）
        self.latencies_us: list[float] = []
        self.lock = threading.Lock()


class InferenceEngine:
    """ONNX 推理引擎：register → create_session → step / predict → close。"""

    def __init__(self):
        import onnxruntime as ort
        self._ort = ort
        self._models: dict[str, dict] = {}   # model_id → {session, info, state_inputs}
        self._sessions: dict[str, _Session] = {}
        self._lock = threading.Lock()

    # ── 模型仓 ───────────────────────────────────────────────────
    @staticmethod
    def _shape(dims, model_id: str, what: str, *, batch_to_one: bool = True) -> list[int]:
        """解析 ONNX 形状：符号维（如 'batch'）在单步推理语境下取 1；特征维必须静态。"""
        out = []
        for k, d in enumerate(dims):
            if isinstance(d, int):
                out.append(d)
            elif batch_to_one and k < len(dims) - 1:
                out.append(1)                             # 前导符号维 = batch/seq → 1
            else:
                raise EngineError(
                    f"模型 {model_id} 的 {what} 末维为符号维 {d!r}，无法确定特征维")
        return out

    def register_model(self, model_id: str, onnx_path: str) -> ModelInfo:
        """注册 ONNX 模型，按 I/O 签名识别 stateful_step / stateless。

        生产导出常带动态轴（batch 等符号维）；单步推理语境统一按 batch=1 处理。
        """
        sess = self._ort.InferenceSession(str(onnx_path), providers=["CPUExecutionProvider"])
        inputs = sess.get_inputs()
        outputs = sess.get_outputs()
        state_in = [i for i in inputs if i.name.startswith(("h_", "c_"))]
        data_in = [i for i in inputs if not i.name.startswith(("h_", "c_"))]
        if len(data_in) != 1:
            raise EngineError(f"模型 {model_id} 应恰有 1 个数据输入，得到 {[i.name for i in data_in]}")

        kind = "stateful_step" if state_in else "stateless"
        in_dim = self._shape(data_in[0].shape, model_id, f"输入 {data_in[0].name}")[-1]
        out_dim = self._shape(outputs[0].shape, model_id, f"输出 {outputs[0].name}")[-1]
        info = ModelInfo(model_id=model_id, kind=kind, input_dim=in_dim,
                         output_dim=out_dim, state_names=[i.name for i in state_in])
        with self._lock:
            self._models[model_id] = {
                "session": sess, "info": info,
                "data_input": data_in[0].name,
                "state_inputs": {i.name: self._shape(i.shape, model_id, f"状态 {i.name}")
                                 for i in state_in},
                "output_names": [o.name for o in outputs],
            }
        return info

    def list_models(self) -> list[ModelInfo]:
        with self._lock:
            return [m["info"] for m in self._models.values()]

    def _get_model(self, model_id: str) -> dict:
        m = self._models.get(model_id)
        if m is None:
            raise EngineError(f"未知模型 {model_id}")
        return m

    # ── 会话式有状态推理（FMU 逐步）──────────────────────────────
    def create_session(self, model_id: str) -> SessionInfo:
        m = self._get_model(model_id)
        states = {name: np.zeros(shape, dtype=np.float32)
                  for name, shape in m["state_inputs"].items()}
        info = SessionInfo(session_id=uuid.uuid4().hex[:16], model_id=model_id,
                           kind=m["info"].kind, input_dim=m["info"].input_dim,
                           output_dim=m["info"].output_dim)
        with self._lock:
            self._sessions[info.session_id] = _Session(info, states)
        return info

    def _get_session(self, session_id: str) -> _Session:
        s = self._sessions.get(session_id)
        if s is None:
            raise EngineError(f"未知会话 {session_id}")
        return s

    def step(self, session_id: str, inputs: np.ndarray) -> tuple[np.ndarray, float]:
        """单步推理：inputs (input_dim,) → (outputs (output_dim,), latency_us)。

        有状态模型引擎代管 h/c（本次输出的新状态自动回灌下一步）。
        """
        s = self._get_session(session_id)
        m = self._get_model(s.info.model_id)
        x = np.asarray(inputs, dtype=np.float32).reshape(1, -1)
        if x.shape[-1] != s.info.input_dim:
            raise EngineError(f"输入维 {x.shape[-1]} ≠ 模型 input_dim {s.info.input_dim}")
        with s.lock:
            feeds = {m["data_input"]: x, **s.states}
            t0 = time.perf_counter()
            outs = m["session"].run(None, feeds)
            lat = (time.perf_counter() - t0) * 1e6
            # 输出约定：outs[0]=y_t，其后按 state_names 顺序为新 h/c
            for i, name in enumerate(m["info"].state_names):
                s.states[name] = outs[1 + i]
            s.latencies_us.append(lat)
            if len(s.latencies_us) > 10000:
                s.latencies_us = s.latencies_us[-5000:]
        return outs[0].reshape(-1), lat

    def reset_session(self, session_id: str) -> SessionInfo:
        """状态归零（新一段仿真），保留会话与统计。"""
        s = self._get_session(session_id)
        with s.lock:
            for name in s.states:
                s.states[name] = np.zeros_like(s.states[name])
        return s.info

    def close_session(self, session_id: str) -> None:
        with self._lock:
            self._sessions.pop(session_id, None)

    def session_stats(self, session_id: str) -> dict:
        s = self._get_session(session_id)
        with s.lock:
            lat = np.asarray(s.latencies_us, dtype=np.float64)
        if lat.size == 0:
            return {"count": 0, "p50_us": 0.0, "p95_us": 0.0, "p99_us": 0.0}
        return {"count": int(lat.size),
                "p50_us": float(np.percentile(lat, 50)),
                "p95_us": float(np.percentile(lat, 95)),
                "p99_us": float(np.percentile(lat, 99))}

    # ── 无状态批式 ───────────────────────────────────────────────
    def predict(self, model_id: str, inputs: np.ndarray) -> tuple[np.ndarray, float]:
        """无状态批推理：inputs (B, input_dim) → (outputs (B, output_dim), latency_us)。"""
        m = self._get_model(model_id)
        if m["info"].kind != "stateless":
            raise EngineError(f"模型 {model_id} 是 {m['info'].kind}，请用会话式 step")
        x = np.asarray(inputs, dtype=np.float32)
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.shape[-1] != m["info"].input_dim:
            raise EngineError(f"输入维 {x.shape[-1]} ≠ 模型 input_dim {m['info'].input_dim}")
        t0 = time.perf_counter()
        out = m["session"].run(None, {m["data_input"]: x})[0]
        lat = (time.perf_counter() - t0) * 1e6
        return out, lat
