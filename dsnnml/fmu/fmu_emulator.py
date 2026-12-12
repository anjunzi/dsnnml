# dsnnml/fmu/fmu_emulator.py
"""
FMU 接口模拟器（Python 级别）

模拟 FMI 3.0 Co-Simulation 的核心调用序列：
  instantiate() → enter_initialization_mode() → exit_initialization_mode()
  → [set_float64 + do_step] × N → terminate()

目的：
  1. 验证 ONNX step model 在 FMI 接口范式下的正确性
  2. 测量 do_step() 的实际延迟
  3. 作为真实 C FMU 包装器的设计参考
"""

from __future__ import annotations
import typing as _typing

import logging
import time
from dataclasses import dataclass
from enum import Enum, auto

import numpy as np
import onnxruntime as ort

from dsnnml.fmu.variable_spec import FMUVariableSpec

logger = logging.getLogger(__name__)


class FMUState(Enum):
    UNINSTANTIATED = auto()
    INSTANTIATED = auto()
    INITIALIZATION = auto()
    STEP_MODE = auto()
    TERMINATED = auto()


@dataclass
class FMUEmulatorConfig:
    onnx_step_model_path: str
    variable_spec: FMUVariableSpec
    step_size_ms: float = 1.0    # FMU 固定步长（毫秒）
    device: str = "cpu"
    enable_timing: bool = True


class FMUEmulator:
    """
    模拟 FMI 3.0 Co-Simulation FMU 行为的 Python 实现。

    调用方（Runtime Service 模拟器）通过以下接口交互：
      set_float64(name, value)   — 设置输入变量
      get_float64(name) → float  — 获取输出变量
      do_step(t, dt)             — 推进一步
    """

    def __init__(self, config: FMUEmulatorConfig):
        self.config = config
        self._state = FMUState.UNINSTANTIATED
        self._session: _typing.Union[ort.InferenceSession, None] = None
        self._step_count = 0
        self._step_times_us: _typing.List[float] = []

        # 变量槽（按 variable_spec 初始化）
        self._inputs: _typing.Dict[str, float] = {}
        self._outputs: _typing.Dict[str, float] = {}
        for v in config.variable_spec.inputs:
            self._inputs[v.name] = 0.0
        for v in config.variable_spec.outputs:
            self._outputs[v.name] = 0.0

        # LSTM 状态（由 instantiate 后从 ONNX 元数据推断）
        self._h: _typing.List[np.ndarray] = []
        self._c: _typing.List[np.ndarray] = []
        self._hidden_dims: _typing.List[int] = []
        self._num_layers: int = 0
        self._input_dim: int = 0
        self._output_dim: int = 0

    # ── FMI 3.0 生命周期 API ────────────────────────────────────

    def instantiate(self) -> None:
        assert self._state == FMUState.UNINSTANTIATED

        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.config.device == "cuda"
            else ["CPUExecutionProvider"]
        )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 1  # FMU 在仿真总线单线程下运行
        opts.inter_op_num_threads = 1

        self._session = ort.InferenceSession(
            self.config.onnx_step_model_path,
            sess_options=opts,
            providers=providers,
        )
        self._infer_lstm_structure()
        self._state = FMUState.INSTANTIATED
        logger.info(f"FMU instantiated: {self.config.onnx_step_model_path}")
        logger.info(f"  LSTM: {self._num_layers} layers, dims={self._hidden_dims}")
        logger.info(f"  I/O: input_dim={self._input_dim}, output_dim={self._output_dim}")

    def enter_initialization_mode(self) -> None:
        assert self._state in (FMUState.INSTANTIATED, FMUState.STEP_MODE), \
            f"非法状态: {self._state}"
        self._state = FMUState.INITIALIZATION

    def exit_initialization_mode(self) -> None:
        assert self._state == FMUState.INITIALIZATION
        self._reset_lstm_state()
        self._step_count = 0
        self._step_times_us = []
        self._state = FMUState.STEP_MODE
        logger.info("FMU initialization complete, ready for do_step()")

    def do_step(
        self,
        current_communication_point: float,
        communication_step_size: float,
    ) -> bool:
        assert self._state == FMUState.STEP_MODE
        t_start = time.perf_counter()

        try:
            x_t = self._read_inputs()
            ort_inputs = self._build_ort_inputs(x_t)
            ort_outputs = self._session.run(None, ort_inputs)  # type: ignore[union-attr]
            self._update_lstm_state(ort_outputs[1:])
            self._write_outputs(ort_outputs[0])
        except Exception as e:
            logger.error(
                f"do_step() error at t={current_communication_point:.4f}: {e}"
            )
            return False

        if self.config.enable_timing:
            self._step_times_us.append((time.perf_counter() - t_start) * 1e6)

        self._step_count += 1
        return True

    def terminate(self) -> None:
        self._state = FMUState.TERMINATED
        logger.info(f"FMU terminated after {self._step_count} steps")

    # ── 变量访问 API ─────────────────────────────────────────────

    def set_float64(self, name: str, value: float) -> None:
        assert name in self._inputs, \
            f"'{name}' 不在输入变量列表: {list(self._inputs.keys())}"
        self._inputs[name] = value

    def get_float64(self, name: str) -> float:
        assert name in self._outputs, \
            f"'{name}' 不在输出变量列表: {list(self._outputs.keys())}"
        return self._outputs[name]

    def set_inputs_batch(self, values: _typing.Dict[str, float]) -> None:
        for name, val in values.items():
            self.set_float64(name, val)

    def get_outputs_batch(self) -> _typing.Dict[str, float]:
        return dict(self._outputs)

    # ── 延迟统计 ─────────────────────────────────────────────────

    def get_timing_stats(self) -> _typing.Dict[str, float]:
        if not self._step_times_us:
            return {}
        arr = np.array(self._step_times_us)
        return {
            "count": float(len(arr)),
            "mean_us": float(np.mean(arr)),
            "p50_us": float(np.percentile(arr, 50)),
            "p95_us": float(np.percentile(arr, 95)),
            "p99_us": float(np.percentile(arr, 99)),
            "max_us": float(np.max(arr)),
            "min_us": float(np.min(arr)),
            "budget_ms": self.config.step_size_ms,
            "budget_us": self.config.step_size_ms * 1000,
            "headroom_ratio": (
                1.0
                - float(np.percentile(arr, 99))
                / (self.config.step_size_ms * 1000)
            ),
        }

    # ── 内部方法 ─────────────────────────────────────────────────

    def _infer_lstm_structure(self) -> None:
        """从 ONNX 输入节点元数据推断 LSTM 层数和各层维度"""
        inputs_meta = self._session.get_inputs()  # type: ignore[union-attr]
        input_names = [m.name for m in inputs_meta]

        dims: _typing.List[int] = []
        i = 0
        while f"h_{i}" in input_names:
            shape = next(m.shape for m in inputs_meta if m.name == f"h_{i}")
            dims.append(int(shape[2]))
            i += 1

        self._hidden_dims = dims
        self._num_layers = len(dims)
        self._input_dim = int(
            next(m.shape[1] for m in inputs_meta if m.name == "x_t")
        )
        outputs_meta = self._session.get_outputs()  # type: ignore[union-attr]
        self._output_dim = int(
            next(m.shape[1] for m in outputs_meta if m.name == "y_t")
        )

    def _reset_lstm_state(self) -> None:
        self._h = [np.zeros((1, 1, d), dtype=np.float32) for d in self._hidden_dims]
        self._c = [np.zeros((1, 1, d), dtype=np.float32) for d in self._hidden_dims]

    def _read_inputs(self) -> np.ndarray:
        spec = self.config.variable_spec
        return np.array(
            [[self._inputs[v.name] for v in spec.inputs]], dtype=np.float32
        )  # (1, input_dim)

    def _build_ort_inputs(self, x_t: np.ndarray) -> _typing.Dict[str, np.ndarray]:
        inputs: _typing.Dict[str, np.ndarray] = {"x_t": x_t}
        for i in range(self._num_layers):
            inputs[f"h_{i}"] = self._h[i]
            inputs[f"c_{i}"] = self._c[i]
        return inputs

    def _update_lstm_state(self, state_outputs: _typing.List[np.ndarray]) -> None:
        for i in range(self._num_layers):
            self._h[i] = state_outputs[2 * i]
            self._c[i] = state_outputs[2 * i + 1]

    def _write_outputs(self, y_t: np.ndarray) -> None:
        spec = self.config.variable_spec
        for j, v in enumerate(spec.outputs):
            self._outputs[v.name] = float(y_t[0, j])


class StatelessSurrogateEmulator:
    """
    无状态「全局条件 → 高维场」代理（POD→GNN 畸变重建）的 FMI 3.0 Co-Simulation 模拟器。

    与 FMUEmulator（主黑匣 LSTM，有 h/c 递归状态、逐标量命名 I/O）并列：本类面向
    **无状态、向量 I/O** 的辅助代理——单输入张量 `cond`(1,cond_dim) → 单输出张量
    `field`(1,field_dim)，没有递归状态（step 之间独立）。目的同样是：在 FMI 生命周期
    范式下验证 reconstruct ONNX 可被「实例化→逐步 do_step」驱动，并量 do_step 的 p99
    延迟，证明畸变场代理也满足 FMU 实时预算（p99 < step 预算）。

    调用序列与 FMUEmulator 一致：
      instantiate() → enter_initialization_mode() → exit_initialization_mode()
      → [set_cond + do_step] × N → terminate()
    """

    def __init__(
        self,
        onnx_path: str,
        *,
        step_size_ms: float = 1.0,
        device: str = "cpu",
        enable_timing: bool = True,
    ):
        self.onnx_path = onnx_path
        self.step_size_ms = step_size_ms
        self.device = device
        self.enable_timing = enable_timing
        self._state = FMUState.UNINSTANTIATED
        self._session: _typing.Union[ort.InferenceSession, None] = None
        self._step_count = 0
        self._step_times_us: _typing.List[float] = []
        self.cond_dim = 0
        self.field_dim = 0
        self._cond: _typing.Union[np.ndarray, None] = None
        self._field: _typing.Union[np.ndarray, None] = None

    # ── FMI 3.0 生命周期 API ────────────────────────────────────

    def instantiate(self) -> None:
        assert self._state == FMUState.UNINSTANTIATED
        providers = (
            ["CUDAExecutionProvider", "CPUExecutionProvider"]
            if self.device == "cuda"
            else ["CPUExecutionProvider"]
        )
        opts = ort.SessionOptions()
        opts.graph_optimization_level = ort.GraphOptimizationLevel.ORT_ENABLE_ALL
        opts.intra_op_num_threads = 1
        opts.inter_op_num_threads = 1
        self._session = ort.InferenceSession(
            self.onnx_path, sess_options=opts, providers=providers
        )
        in_meta = self._session.get_inputs()[0]
        out_meta = self._session.get_outputs()[0]
        self._in_name = in_meta.name
        self.cond_dim = int(in_meta.shape[1])
        self.field_dim = int(out_meta.shape[1])
        self._cond = np.zeros((1, self.cond_dim), dtype=np.float32)
        self._field = np.zeros((1, self.field_dim), dtype=np.float32)
        self._state = FMUState.INSTANTIATED
        logger.info(
            f"Surrogate FMU instantiated: {self.onnx_path} "
            f"(cond_dim={self.cond_dim} → field_dim={self.field_dim})"
        )

    def enter_initialization_mode(self) -> None:
        assert self._state in (FMUState.INSTANTIATED, FMUState.STEP_MODE)
        self._state = FMUState.INITIALIZATION

    def exit_initialization_mode(self) -> None:
        assert self._state == FMUState.INITIALIZATION
        self._step_count = 0
        self._step_times_us = []
        self._state = FMUState.STEP_MODE

    def set_cond(self, cond: np.ndarray) -> None:
        """设置全局条件向量（长度 cond_dim）。"""
        arr = np.asarray(cond, dtype=np.float32).reshape(1, self.cond_dim)
        self._cond = arr

    def get_field(self) -> np.ndarray:
        """取最近一步重建出的全场（长度 field_dim）的副本。"""
        assert self._field is not None
        return self._field[0].copy()

    def do_step(
        self,
        current_communication_point: float,
        communication_step_size: float,
    ) -> bool:
        assert self._state == FMUState.STEP_MODE
        t_start = time.perf_counter()
        try:
            outs = self._session.run(  # type: ignore[union-attr]
                None, {self._in_name: self._cond}
            )
            self._field = outs[0]
        except Exception as e:  # noqa: BLE001
            logger.error(
                f"surrogate do_step() error at t={current_communication_point:.4f}: {e}"
            )
            return False
        if self.enable_timing:
            self._step_times_us.append((time.perf_counter() - t_start) * 1e6)
        self._step_count += 1
        return True

    def terminate(self) -> None:
        self._state = FMUState.TERMINATED

    def get_timing_stats(self) -> _typing.Dict[str, float]:
        if not self._step_times_us:
            return {}
        arr = np.array(self._step_times_us)
        budget_us = self.step_size_ms * 1000.0
        return {
            "count": float(len(arr)),
            "mean_us": float(np.mean(arr)),
            "p50_us": float(np.percentile(arr, 50)),
            "p95_us": float(np.percentile(arr, 95)),
            "p99_us": float(np.percentile(arr, 99)),
            "max_us": float(np.max(arr)),
            "min_us": float(np.min(arr)),
            "budget_ms": self.step_size_ms,
            "budget_us": budget_us,
            "headroom_ratio": 1.0 - float(np.percentile(arr, 99)) / budget_us,
        }
