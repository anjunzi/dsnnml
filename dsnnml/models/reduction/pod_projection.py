"""Continuous LTI -> affine POD Galerkin dynamics with fixed-period ZOH.

Library-only CPU contract. Not snapshot identification, a general PDE solver,
stability certification, or production admission. Existing POD fitting is reused.
"""

import hashlib
import json
from dataclasses import dataclass

import numpy as np
from scipy.linalg import expm

from dsnnml.domain.fixed_pod_geometry import projection_dimensions_valid, projection_rollout_cost

from .pod import PODReducer
from .state_space import StateSpaceModel
from .trajectory_metrics import coordinate_errors


def _owned(value):
    if value.device.type != "cpu" or value.is_complex():
        raise ValueError("POD投影仅接受CPU实数张量，不隐式复制GPU数据。")
    array = np.array(value.detach().numpy(), dtype=np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ValueError("POD投影输入必须全部有限。")
    return array


def _finite(value):
    if not np.isfinite(value).all():
        raise ValueError("POD投影数值溢出或产生非有限结果。")
    return value


@dataclass(frozen=True)
class _ProjectedPODLTI:
    basis: np.ndarray
    mean: np.ndarray
    A: np.ndarray
    B: np.ndarray
    C: np.ndarray
    D: np.ndarray
    drift: np.ndarray
    output_offset: np.ndarray
    step_A: np.ndarray
    step_B: np.ndarray
    step_drift: np.ndarray
    sample_period_seconds: float
    identity_sha256: str

    def _values(self, value, width):
        array = np.asarray(value)
        if (array.ndim not in (1, 2) or array.shape[-1] != width or array.size > 1024 * 1024
                or array.dtype.kind not in "fiu"):
            raise ValueError("状态/控制须为匹配末轴的有限实数向量或二维批，最多1048576元素。")
        return _finite(np.array(array, dtype=np.float64, copy=True))

    def encode(self, state):
        return _finite((self._values(state, len(self.mean)) - self.mean) @ self.basis)

    def decode(self, coefficients):
        return _finite(self._values(coefficients, len(self.A)) @ self.basis.T + self.mean)

    def _pair(self, coefficients, control):
        z, u = self._values(coefficients, len(self.A)), self._values(control, self.B.shape[1])
        if z.shape[:-1] != u.shape[:-1]:
            raise ValueError("系数与控制批维必须相同，不进行隐式广播。")
        return z, u

    def derivative(self, coefficients, control):
        z, u = self._pair(coefficients, control)
        return _finite(z @ self.A.T + u @ self.B.T + self.drift)

    def output(self, coefficients, control):
        """Output at the supplied state/time, not after advancing a step."""
        z, u = self._pair(coefficients, control)
        return _finite(z @ self.C.T + u @ self.D.T + self.output_offset)

    def step(self, coefficients, control):
        """One fixed period, control held constant; no hidden state or Euler approximation."""
        z, u = self._pair(coefficients, control)
        return _finite(z @ self.step_A.T + u @ self.step_B.T + self.step_drift)

    def rollout(self, initial_state, controls, *, times_seconds):
        """Open-loop ZOH trajectory: T controls, T+1 states, T left-end outputs.

        Initial full state is projected once. No teacher forcing or implicit
        terminal control; times are relative seconds beginning at zero.
        """
        x = self._values(initial_state, len(self.mean))
        u = self._values(controls, self.B.shape[1])
        times = np.asarray(times_seconds)
        if x.ndim != 1 or u.ndim != 2 or not 1 <= len(u) <= 10000:
            raise ValueError("轨迹要求一个全阶初态和1至10000个二维控制行。")
        steps = len(u)
        r, n, m, p = len(self.A), len(self.mean), self.B.shape[1], self.C.shape[0]
        cost = projection_rollout_cost(steps, n, r, m, p)
        if cost["return_elements"] > 1024 * 1024:
            raise ValueError("轨迹返回数组超过1048576元素预算。")
        if cost["multiply_adds"] > 50000000:
            raise ValueError("轨迹计算超过5000万乘加预算。")
        if times.shape != (steps + 1,) or times.dtype.kind not in "fiu":
            raise ValueError("时间须为T+1个实数秒，控制须为T行。")
        times = _finite(np.array(times, dtype=np.float64, copy=True))
        expected = _finite(np.arange(steps + 1) * self.sample_period_seconds)
        if (times[0] != 0 or not np.all(np.diff(times) > 0)
                or not np.allclose(times, expected, rtol=0,
                                   atol=self.sample_period_seconds * 1e-8)):
            raise ValueError("时间须从0秒开始并严格匹配固定采样周期，不插值或重采样。")
        z = np.empty((steps + 1, len(self.A)))
        outputs = np.empty((steps, self.C.shape[0]))
        z[0] = self.encode(x)
        for index in range(steps):
            outputs[index] = self.output(z[index], u[index])
            z[index + 1] = self.step(z[index], u[index])
        states = self.decode(z)
        return {"times_seconds": times, "coefficients": z, "states": states,
                "outputs": outputs, "output_times_seconds": times[:-1].copy(),
                "initial_projection_residual": _finite(x - states[0]),
                "projection_identity_sha256": self.identity_sha256}

    def evaluate_trajectory(self, initial_state, controls, *, times_seconds,
                            reference_states, reference_outputs):
        """Per-coordinate errors on an explicit reference, never an energy score.

        References must use the same ordered coordinates and units as the
        source. This numeric layer cannot certify those physical semantics.
        """
        states = self._values(reference_states, len(self.mean))
        outputs = self._values(reference_outputs, self.C.shape[0])
        prediction = self.rollout(initial_state, controls, times_seconds=times_seconds)
        if states.shape != prediction["states"].shape or outputs.shape != prediction["outputs"].shape:
            raise ValueError("参考轨迹必须是T+1行状态、T行区间起点输出，不广播或截断。")
        if not np.array_equal(states[0], self._values(initial_state, len(self.mean))):
            raise ValueError("参考轨迹初态必须与预测使用的全阶初态一致。")

        return {"projection_identity_sha256": self.identity_sha256,
                "interval_count": len(prediction["outputs"]),
                "state_error": coordinate_errors(prediction["states"], states),
                "output_error": coordinate_errors(prediction["outputs"], outputs),
                "initial_projection_residual": prediction["initial_projection_residual"].tolist(),
                "evaluation_scope": "supplied_trajectory_only"}


def project_pod_lti(system, pod, *, sample_period_seconds):
    """Build an owned affine ROM from existing CPU models without fitting.

    x=mean+V z; zdot=V.T A V z+V.T B u+V.T A mean;
    y=C V z+D u+C mean. Euclidean orthonormal V only; no mass matrix.
    n<=2048, r<=256, 1<=m<=128, 1<=p<=512; no stability guarantee.
    """
    if not isinstance(system, StateSpaceModel) or not isinstance(pod, PODReducer):
        raise ValueError("需要已有连续StateSpaceModel及固定PODReducer，不从快照猜测算子。")
    if (isinstance(sample_period_seconds, bool) or not isinstance(sample_period_seconds, (int, float))
            or not np.isfinite(sample_period_seconds) or sample_period_seconds <= 0):
        raise ValueError("采样周期必须显式为有限正数秒。")
    if system.A.ndim != 2 or pod.basis.ndim != 2 or system.B.ndim != 2 or system.C.ndim != 2:
        raise ValueError("算子与基底必须二维。")
    n, r = pod.basis.shape
    m, p = system.B.shape[1], system.C.shape[0]
    if (not projection_dimensions_valid(n, r, m, p)
            or tuple(system.A.shape) != (n, n) or tuple(system.B.shape) != (n, m)
            or tuple(system.C.shape) != (p, n) or tuple(system.D.shape) != (p, m)
            or tuple(pod.field_mean.shape) != (n,)):
        raise ValueError("算子/均值/基底维度不匹配或超过受控投影预算。")
    A, B, C, D, V, mean = (_owned(t) for t in
                         (system.A, system.B, system.C, system.D, pod.basis, pod.field_mean))
    if not np.allclose(V.T @ V, np.eye(r), rtol=0, atol=1e-5):
        raise ValueError("POD基底必须欧氏列正交归一，不自动正交化改变坐标身份。")
    ar, br, cr, drift, offset = V.T @ A @ V, V.T @ B, C @ V, V.T @ A @ mean, C @ mean
    augmented = np.zeros((r + m + 1, r + m + 1))
    augmented[:r, :r], augmented[:r, r:r + m], augmented[:r, -1] = ar, br, drift
    with np.errstate(over="ignore", invalid="ignore"):
        sampled = _finite(expm(_finite(augmented * sample_period_seconds)))
    digest = hashlib.sha256(json.dumps({"contract": "pod-affine-lti-zoh-v1",
        "sample_period_seconds": float(sample_period_seconds)}, sort_keys=True).encode())
    for array in (A, B, C, D, V, mean):
        digest.update(json.dumps(list(array.shape)).encode())
        digest.update(array.astype("<f8", copy=False).tobytes())
    values = [V, mean, ar, br, cr, D, drift, offset, sampled[:r, :r].copy(),
              sampled[:r, r:r + m].copy(), sampled[:r, -1].copy()]
    for value in values:
        _finite(value).setflags(write=False)
    return _ProjectedPODLTI(*values, float(sample_period_seconds), digest.hexdigest())
