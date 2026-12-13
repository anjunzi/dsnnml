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

import copy
import hashlib
import math
import threading
import time
import typing as _typing
import uuid
from dataclasses import dataclass, field, replace
from pathlib import Path

import numpy as np

from .registry import MAX_MODEL_BYTES, ModelRegistry, RegistryError, validate_model_id
from .storage_scope import ManagedStorageError, require_independent_path


class EngineError(ValueError):
    """推理引擎错误（未知模型/会话、维度不符等）。"""


class EngineConflictError(EngineError):
    """会话绑定已变化；调用者必须重新读取身份，不能盲目重试。"""


class EngineCanceledError(EngineError):
    """调用方在状态提交之前取消。"""


@dataclass
class ModelInfo:
    model_id: str
    kind: str                                # "stateful_step" | "stateless"
    input_dim: int
    output_dim: int
    state_names: _typing.List[str] = field(default_factory=list)   # 有状态：h_0,c_0,…
    model_sha256: str = ""


@dataclass
class SessionInfo:
    session_id: str
    model_id: str
    kind: str
    input_dim: int
    output_dim: int
    model_sha256: str = ""
    binding_revision: int = 1
    rollback_model_id: str = ""
    rollback_model_sha256: str = ""


@dataclass(frozen=True)
class StepResult:
    outputs: np.ndarray
    latency_us: float
    model_id: str
    model_sha256: str
    binding_revision: int


@dataclass(frozen=True)
class PairedStepResult:
    outputs: np.ndarray
    high: StepResult
    low: StepResult


class _Session:
    def __init__(self, info: SessionInfo, states: _typing.Dict[str, np.ndarray]):
        self.info = info
        self.states = states                 # 有状态模型的 h/c 当前值（无状态为空 dict）
        self.latencies_us: _typing.List[float] = []
        self.lock = threading.Lock()
        self.rollback = None
        self.closed = False


class InferenceEngine:
    """ONNX 推理引擎：register → create_session → step / predict → close。"""

    def __init__(self, *, registry_dir=None, device="cpu"):
        if device != "cpu":
            from .cuda_onnx import require_cuda
            try:
                require_cuda(device)
            except ValueError as exc:
                raise EngineError(str(exc)) from exc
        self._device = device
        import onnxruntime as ort
        self._ort = ort
        self._models: _typing.Dict[str, dict] = {}   # model_id → {session, info, state_inputs}
        self._sessions: _typing.Dict[str, _Session] = {}
        self._lock = threading.Lock()
        self._registry = None
        if registry_dir is not None:
            try:
                registry = ModelRegistry(registry_dir)
                for model_id, raw in registry.snapshots():
                    self._register_snapshot(model_id, raw)
                self._registry = registry
            except ManagedStorageError as exc:
                raise EngineError(str(exc)) from exc
            except (OSError, ValueError) as exc:
                raise EngineError("推理模型登记加载失败；拒绝启动不完整模型集合") from exc

    # ── 模型仓 ───────────────────────────────────────────────────
    @staticmethod
    def _shape(dims, model_id: str, what: str, *, batch_to_one: bool = True) -> _typing.List[int]:
        """解析 ONNX 形状：符号维（如 'batch'）在单步推理语境下取 1；特征维必须静态。"""
        out = []
        for k, d in enumerate(dims):
            if isinstance(d, int) and d > 0:
                out.append(d)
            elif not isinstance(d, int) and batch_to_one and k < len(dims) - 1:
                out.append(1)                             # 前导符号维 = batch/seq → 1
            else:
                raise EngineError(
                    f"模型 {model_id} 的 {what} 末维为符号维 {d!r}，无法确定特征维")
        return out

    def _contract(self, inputs, outputs, model_id):
        """Validate this vector/step transport, not arbitrary ONNX architectures."""
        if any(item.type != "tensor(float)" for item in inputs + outputs):
            raise EngineError("推理输入输出必须为float32张量")
        states = [item for item in inputs if item.name.startswith(("h_", "c_"))]
        data = [item for item in inputs if item not in states]
        if len(data) != 1:
            raise EngineError("模型应恰有1个数据输入")
        state_outputs = {item.name + "_new" for item in states}
        by_name = {item.name: item for item in outputs}
        if not state_outputs.issubset(by_name):
            raise EngineError("状态输出须按输入名追加_new完整提供")
        data_outputs = [item for item in outputs if item.name not in state_outputs]
        if len(data_outputs) != 1:
            raise EngineError("模型应恰有1个数据输出，不能包含额外输出")
        for item in data + data_outputs:
            if len(item.shape) != 2:
                raise EngineError("当前推理合同只接收二维数据张量(batch, features)")
            self._shape(item.shape, model_id, item.name)
        if states and any(isinstance(item.shape[0], int) and item.shape[0] != 1
                          for item in data + data_outputs):
            raise EngineError("有状态单步模型的固定batch必须为1")
        state_shapes = {}
        for item in states:
            if not item.shape:
                raise EngineError("状态必须为非标量张量")
            shape = self._shape(item.shape, model_id, item.name)
            other = self._shape(by_name[item.name + "_new"].shape, model_id, item.name + "_new")
            if shape != other:
                raise EngineError("状态输入输出形状不匹配")
            state_shapes[item.name] = shape
        return data[0], data_outputs[0], state_shapes

    @staticmethod
    def _result(value, shape):
        if value.dtype != np.float32 or value.shape != tuple(shape) or not np.isfinite(value).all():
            raise EngineError("模型输出形状、类型或有限值不符合推理合同")
        return value.copy()

    @staticmethod
    def _run(model, feeds):
        try:
            return model["session"].run(model["output_names"], feeds)
        except Exception as exc:
            raise EngineError("模型执行失败，未更新会话状态") from exc

    @staticmethod
    def _input(model, inputs, *, step=False):
        try:
            x = np.asarray(inputs, dtype=np.float32)
        except (TypeError, ValueError, OverflowError) as exc:
            raise EngineError("输入必须可表示为float32张量") from exc
        if x.ndim == 1:
            x = x.reshape(1, -1)
        if x.ndim != 2 or x.shape[0] < 1 or (step and x.shape[0] != 1):
            raise EngineError("输入必须为非空二维batch，step仅允许单样本")
        if x.shape[1] != model["info"].input_dim:
            raise EngineError(f"输入维 {x.shape[1]} ≠ 模型 input_dim {model['info'].input_dim}")
        if not np.isfinite(x).all():
            raise EngineError("输入必须为有限float32值")
        for batch in model["data_batches"]:
            if isinstance(batch, int) and x.shape[0] != batch:
                raise EngineError("输入batch不符合模型固定batch")
        return x

    def register_model(self, model_id: str, onnx_path: str) -> ModelInfo:
        """注册 ONNX 模型，按 I/O 签名识别 stateful_step / stateless。

        生产导出常带动态轴（batch 等符号维）；单步推理语境统一按 batch=1 处理。
        """
        try:
            validate_model_id(model_id)
        except RegistryError as exc:
            raise EngineError(str(exc)) from exc
        try:
            require_independent_path(onnx_path)
            with Path(onnx_path).open("rb") as stream:
                raw = stream.read(MAX_MODEL_BYTES + 1)
            require_independent_path(onnx_path)
        except ManagedStorageError as exc:
            raise EngineError(str(exc)) from exc
        except (OSError, TypeError) as exc:
            raise EngineError("模型文件不可读") from exc
        return self._register_snapshot(model_id, raw)

    def _register_snapshot(self, model_id, raw):
        if not 0 < len(raw) <= MAX_MODEL_BYTES:
            raise EngineError("模型文件须为不超过128MiB的自包含ONNX")
        digest = hashlib.sha256(raw).hexdigest()
        with self._lock:
            existing = self._models.get(model_id)
            if existing is not None:
                if existing["info"].model_sha256 != digest:
                    raise EngineError("模型ID已绑定其它字节版本；请注册新ID，不可覆盖")
                self._persist(model_id, raw)
                return copy.deepcopy(existing["info"])
        # Load exactly the hashed snapshot, never reopen a mutable path in ORT.
        try:
            if self.device == "cpu":
                sess = self._ort.InferenceSession(raw, providers=["CPUExecutionProvider"])
            else:
                from .cuda_onnx import CudaOnnxSession
                sess = CudaOnnxSession(raw, device=self.device)
        except Exception as exc:
            raise EngineError("无法加载自包含ONNX模型") from exc
        inputs = sess.get_inputs()
        outputs = sess.get_outputs()
        data_in, data_out, state_shapes = self._contract(inputs, outputs, model_id)
        kind = "stateful_step" if state_shapes else "stateless"
        in_dim = data_in.shape[-1]
        out_dim = data_out.shape[-1]
        info = ModelInfo(model_id=model_id, kind=kind, input_dim=in_dim,
                         output_dim=out_dim, state_names=list(state_shapes), model_sha256=digest)
        with self._lock:
            existing = self._models.get(model_id)
            if existing is not None:
                if existing["info"].model_sha256 != digest:
                    raise EngineError("模型ID在注册期间已绑定其它版本；不可覆盖")
                self._persist(model_id, raw)
                return copy.deepcopy(existing["info"])
            self._persist(model_id, raw)
            self._models[model_id] = {
                "session": sess, "info": info,
                "data_input": data_in.name,
                "data_batches": (data_in.shape[0], data_out.shape[0]),
                "state_inputs": state_shapes,
                "output_names": [data_out.name] + [name + "_new" for name in state_shapes],
            }
        return copy.deepcopy(info)

    def _persist(self, model_id, raw):
        if self._registry is not None:
            try:
                self._registry.put(model_id, raw)
            except (OSError, ValueError) as exc:
                raise EngineError("推理模型登记写入失败或版本冲突；未发布到当前引擎") from exc

    @property
    def device(self):
        return self._device

    def execution_info(self, model_id):
        """CUDA operator names from the first call; empty before that call."""
        model = self._get_model(model_id)
        if self.device == "cpu":
            return dict(device="cpu", provider="CPUExecutionProvider", cuda_ops=[], cpu_ops=[])
        return model["session"].execution_info()

    def list_models(self) -> _typing.List[ModelInfo]:
        with self._lock:
            return [copy.deepcopy(m["info"]) for m in self._models.values()]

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
                           output_dim=m["info"].output_dim, model_sha256=m["info"].model_sha256)
        with self._lock:
            self._sessions[info.session_id] = _Session(info, states)
        return copy.deepcopy(info)

    def _get_session(self, session_id: str) -> _Session:
        s = self._sessions.get(session_id)
        if s is None:
            raise EngineError(f"未知会话 {session_id}")
        return s

    @staticmethod
    def _ensure_open(session):
        if session.closed:
            raise EngineError("未知会话（已关闭）")

    def session_info(self, session_id: str) -> SessionInfo:
        """读取原子绑定快照；revision仅表示切换/回退，不是仿真步号。"""
        session = self._get_session(session_id)
        with session.lock:
            self._ensure_open(session)
            return copy.deepcopy(session.info)

    @staticmethod
    def _check_binding(session, expected_revision, expected_model_sha256):
        if type(expected_revision) is not int or expected_revision < 1:
            raise EngineError("expected_revision必须为正整数")
        if (session.info.binding_revision != expected_revision
                or session.info.model_sha256 != expected_model_sha256):
            raise EngineConflictError("会话绑定版本或模型摘要已变化，请重新读取会话")

    def switch_session(self, session_id: str, target_model_id: str, *,
                       expected_revision: int, expected_model_sha256: str,
                       target_model_sha256: str, state_policy: str) -> SessionInfo:
        """显式切换到新ID，重置状态；保存一份切换线性化时刻的回退快照。

        仅验证张量接口，不认证物理语义/质量/发布审批。不自动迁移隐藏状态。
        连续切换会替换上一份快照，回退不是多级历史栈。
        """
        if state_policy != "reset":
            raise EngineError("切换state_policy必须显式为reset，不支持跨版本状态继承")
        target = self._get_model(target_model_id)
        if target["info"].model_sha256 != target_model_sha256:
            raise EngineConflictError("目标模型摘要不匹配")
        session = self._get_session(session_id)
        with session.lock:
            self._ensure_open(session)
            self._check_binding(session, expected_revision, expected_model_sha256)
            before, after = session.info, target["info"]
            if before.model_id == target_model_id:
                raise EngineError("目标模型已是当前模型；不执行重复切换")
            if ((before.kind, before.input_dim, before.output_dim)
                    != (after.kind, after.input_dim, after.output_dim)):
                raise EngineError("切换要求相同推理类型、输入维和输出维")
            if any(isinstance(batch, int) and batch != 1 for batch in target["data_batches"]):
                raise EngineError("目标模型不支持单样本会话")
            states = {name: np.zeros(shape, dtype=np.float32)
                      for name, shape in target["state_inputs"].items()}
            snapshot = (copy.deepcopy(before), copy.deepcopy(session.states))
            info = replace(before, model_id=target_model_id, model_sha256=after.model_sha256,
                           binding_revision=before.binding_revision + 1,
                           rollback_model_id=before.model_id,
                           rollback_model_sha256=before.model_sha256)
            session.rollback = snapshot
            session.states = states
            session.info = info
            session.latencies_us = []
            return copy.deepcopy(info)

    def rollback_session(self, session_id: str, *, expected_revision: int,
                         expected_model_sha256: str, state_policy: str) -> SessionInfo:
        """恢复最近一次切换前的模型和隐藏状态；不撤销外部输出/仿真时间。"""
        if state_policy != "restore_snapshot":
            raise EngineError("回退state_policy必须显式为restore_snapshot")
        session = self._get_session(session_id)
        with session.lock:
            self._ensure_open(session)
            self._check_binding(session, expected_revision, expected_model_sha256)
            if session.rollback is None:
                raise EngineConflictError("无可用回退快照")
            old_info, old_states = session.rollback
            info = replace(old_info, binding_revision=session.info.binding_revision + 1,
                           rollback_model_id="", rollback_model_sha256="")
            session.info = info
            session.states = old_states
            session.rollback = None
            session.latencies_us = []
            return copy.deepcopy(info)

    def step(self, session_id: str, inputs: np.ndarray) -> _typing.Tuple[np.ndarray, float]:
        """普通单步推理；需要固定版本或执行身份时使用step_with_identity。"""
        result = self.step_with_identity(session_id, inputs)
        return result.outputs, result.latency_us

    def step_with_identity(self, session_id: str, inputs: np.ndarray, *,
                           expected_revision: _typing.Union[int, None] = None,
                           expected_model_sha256: _typing.Union[str, None] = None) -> StepResult:
        """锁内核对绑定、执行并捕获身份；预期版本与摘要须同时提供或同时省略。"""
        if (expected_revision is None) != (expected_model_sha256 is None):
            raise EngineError("预期版本和模型摘要必须同时提供")
        s = self._get_session(session_id)
        with s.lock:
            self._ensure_open(s)
            if expected_revision is not None:
                self._check_binding(s, expected_revision, expected_model_sha256)
            m = self._get_model(s.info.model_id)
            x = self._input(m, inputs, step=True)
            feeds = {m["data_input"]: x, **s.states}
            t0 = time.perf_counter()
            outs = self._run(m, feeds)
            lat = (time.perf_counter() - t0) * 1e6
            y = self._result(outs[0], (1, m["info"].output_dim))
            next_states = {name: self._result(outs[i + 1], shape)
                           for i, (name, shape) in enumerate(m["state_inputs"].items())}
            # Commit only after every output is validated, never partial feedback.
            s.states = next_states
            s.latencies_us.append(lat)
            if len(s.latencies_us) > 10000:
                s.latencies_us = s.latencies_us[-5000:]
            return StepResult(y.reshape(-1), lat, s.info.model_id,
                              s.info.model_sha256, s.info.binding_revision)

    def snapshot_paired_sessions(self, high, low):
        """Detached consistent native state of an owned pair; no file writing."""
        if not isinstance(high, SessionInfo) or not isinstance(low, SessionInfo) or high.session_id == low.session_id:
            raise EngineError("双轨快照需要两个不同会话")
        sessions = [self._get_session(ref.session_id) for ref in (high, low)]
        ordered = sorted(zip((high.session_id, low.session_id), sessions), key=lambda item: item[0])
        with ordered[0][1].lock, ordered[1][1].lock:
            for ref, session in zip((high, low), sessions):
                self._ensure_open(session)
                self._check_binding(session, ref.binding_revision, ref.model_sha256)
                if ref.model_id != session.info.model_id:
                    raise EngineConflictError("双轨快照模型标识已变化")
            if sum(value.nbytes for session in sessions for value in session.states.values()) > 8 * 1024 * 1024:
                raise EngineError("双轨持久化状态超过8MiB预算")
            return {side: {"model_id": session.info.model_id, "model_sha256": session.info.model_sha256,
                "states": {name: value.copy() for name, value in session.states.items()}}
                for side, session in zip(("high", "low"), sessions)}

    def restore_paired_sessions(self, snapshot):
        """Restore two NEW sessions from validated native arrays, never pickle.

        Internal recovery primitive, not a file loader or proof of provenance.
        Both registered model hashes, state keys/shapes/dtypes and the combined
        8 MiB state budget are checked before publishing either session.
        """
        if not isinstance(snapshot, dict) or set(snapshot) != {"high", "low"}:
            raise EngineError("双轨状态快照须完整包含两侧")
        prepared = []
        elements = 0
        for side in ("high", "low"):
            item = snapshot[side]
            if not isinstance(item, dict) or set(item) != {"model_id", "model_sha256", "states"}:
                raise EngineError("双轨状态快照字段无效")
            if not isinstance(item["model_id"], str):
                raise EngineError("双轨状态模型ID无效")
            model = self._get_model(item["model_id"])
            info = model["info"]
            if info.kind != "stateful_step" or item["model_sha256"] != info.model_sha256:
                raise EngineConflictError("双轨恢复模型身份不符")
            states = item["states"]
            if not isinstance(states, dict) or set(states) != set(model["state_inputs"]):
                raise EngineError("双轨恢复状态字段不符")
            copied = {}
            for name, shape in model["state_inputs"].items():
                value = states[name]
                if (not isinstance(value, np.ndarray) or value.dtype != np.float32
                        or value.shape != tuple(shape)):
                    raise EngineError("双轨恢复状态形状或类型不符")
                elements += value.size
                if elements > 2 * 1024 * 1024:
                    raise EngineError("双轨恢复状态超过8MiB预算")
                if not np.isfinite(value).all():
                    raise EngineError("双轨恢复状态必须有限")
                copied[name] = value.copy()
            session_info = SessionInfo(uuid.uuid4().hex[:16], info.model_id, info.kind,
                info.input_dim, info.output_dim, info.model_sha256)
            prepared.append(_Session(session_info, copied))
        # Do all fallible preparation before publishing either side.
        references = tuple(copy.deepcopy(session.info) for session in prepared)
        with self._lock:
            self._sessions.update({session.info.session_id: session for session in prepared})
        return references

    def paired_step_with_identity(self, high: SessionInfo, low: SessionInfo, inputs,
                                  *, high_weight: float, check_cancelled=None,
                                  before_commit=None) -> PairedStepResult:
        """两会话同输入原子推进并混合；不推断单位或跨模型隐藏状态映射。

        调用方负责时间顺序、权重窗口和物理语义。锁按会话ID排序，核验两侧
        绑定后才推理；所有输出/状态/混合验证完成后一起提交。无HTTP入口。
        """
        if (not isinstance(high, SessionInfo) or not isinstance(low, SessionInfo)
                or high.session_id == low.session_id):
            raise EngineError("双轨推进需要两个不同会话的身份快照")
        if type(high_weight) not in (int, float) or not math.isfinite(high_weight) or not 0 <= high_weight <= 1:
            raise EngineError("高侧权重必须为0到1的有限实数")
        sessions = [self._get_session(ref.session_id) for ref in (high, low)]
        ordered = sorted(zip((high.session_id, low.session_id), sessions), key=lambda item: item[0])
        with ordered[0][1].lock, ordered[1][1].lock:
            if check_cancelled is not None:
                check_cancelled()
            models = []
            for ref, session in zip((high, low), sessions):
                self._ensure_open(session)
                self._check_binding(session, ref.binding_revision, ref.model_sha256)
                if ref.model_id != session.info.model_id:
                    raise EngineConflictError("双轨会话模型标识已变化")
                models.append(self._get_model(session.info.model_id))
            if ((models[0]["info"].input_dim, models[0]["info"].output_dim)
                    != (models[1]["info"].input_dim, models[1]["info"].output_dim)):
                raise EngineError("双轨推进要求输入输出维度一致")
            prepared = [self._input(model, inputs, step=True) for model in models]
            results, states, latencies = [], [], []
            for session, model, x in zip(sessions, models, prepared):
                feeds = {model["data_input"]: x.copy(), **{name: value.copy() for name, value in session.states.items()}}
                started = time.perf_counter()
                outs = self._run(model, feeds)
                if check_cancelled is not None:
                    check_cancelled()
                latency = (time.perf_counter() - started) * 1e6
                y = self._result(outs[0], (1, model["info"].output_dim)).copy()
                states.append({name: self._result(outs[i + 1], shape).copy()
                               for i, (name, shape) in enumerate(model["state_inputs"].items())})
                history = session.latencies_us + [latency]
                latencies.append(history[-5000:] if len(history) > 10000 else history)
                results.append(StepResult(y.reshape(-1), latency, session.info.model_id,
                                          session.info.model_sha256, session.info.binding_revision))
            mixed = (high_weight * results[0].outputs.astype(np.float64)
                     + (1 - high_weight) * results[1].outputs.astype(np.float64))
            if not np.isfinite(mixed).all():
                raise EngineError("双轨混合输出非有限")
            result = PairedStepResult(mixed, results[0], results[1])
            if check_cancelled is not None:
                check_cancelled()
            if before_commit is not None:
                # An owned persistence adapter receives detached candidate state.
                # Failure must occur before either live track advances. Once it
                # returns, do not cancel between durable and in-memory commit.
                if sum(value.nbytes for state in states for value in state.values()) > 8 * 1024 * 1024:
                    raise EngineError("双轨持久化状态超过8MiB预算")
                snapshot = {side: {"model_id": session.info.model_id,
                    "model_sha256": session.info.model_sha256,
                    "states": {name: value.copy() for name, value in state.items()}}
                    for side, session, state in zip(("high", "low"), sessions, states)}
                before_commit(snapshot, copy.deepcopy(result))
            for session, next_states, history in zip(sessions, states, latencies):
                session.states = next_states
                session.latencies_us = history
            return result

    def reset_session(self, session_id: str) -> SessionInfo:
        """状态归零（新一段仿真），保留会话与统计。"""
        s = self._get_session(session_id)
        with s.lock:
            self._ensure_open(s)
            for name in s.states:
                s.states[name] = np.zeros_like(s.states[name])
            return copy.deepcopy(s.info)

    def close_session(self, session_id: str) -> None:
        with self._lock:
            session = self._sessions.pop(session_id, None)
        if session is not None:
            with session.lock:
                session.closed = True
                session.rollback = None
                session.states = {}

    def session_stats(self, session_id: str) -> dict:
        s = self._get_session(session_id)
        with s.lock:
            self._ensure_open(s)
            lat = np.asarray(s.latencies_us, dtype=np.float64)
        if lat.size == 0:
            return {"count": 0, "p50_us": 0.0, "p95_us": 0.0, "p99_us": 0.0}
        return {"count": int(lat.size),
                "p50_us": float(np.percentile(lat, 50)),
                "p95_us": float(np.percentile(lat, 95)),
                "p99_us": float(np.percentile(lat, 99))}

    # ── 无状态批式 ───────────────────────────────────────────────
    def predict(self, model_id: str, inputs: np.ndarray) -> _typing.Tuple[np.ndarray, float]:
        """无状态批推理：inputs (B, input_dim) → (outputs (B, output_dim), latency_us)。"""
        m = self._get_model(model_id)
        if m["info"].kind != "stateless":
            raise EngineError(f"模型 {model_id} 是 {m['info'].kind}，请用会话式 step")
        x = self._input(m, inputs)
        t0 = time.perf_counter()
        out = self._run(m, {m["data_input"]: x})[0]
        lat = (time.perf_counter() - t0) * 1e6
        return self._result(out, (x.shape[0], m["info"].output_dim)), lat
