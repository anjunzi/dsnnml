"""Fixed-basis, discrete affine controlled identification from sampled trajectories.

No basis fitting, derivative estimation, continuous-time conversion, or hidden
state. Training trajectories are independent; never pair across their boundaries.
Library contract only: physical metadata and owned artifacts belong to delivery.
"""

import hashlib
import json
from dataclasses import dataclass

import numpy as np

from dsnnml.domain.fixed_pod_geometry import identification_fit_cost, identification_rollout_cost

from .trajectory_metrics import coordinate_errors


def _array(value, ndim):
    array = np.asarray(value)
    if array.ndim != ndim or array.dtype.kind not in "fiu" or array.size > 1048576:
        raise ValueError("辨识数组须为指定维数的实数数组，最多1048576元素。")
    array = np.array(array, dtype=np.float64, copy=True)
    if not np.isfinite(array).all():
        raise ValueError("辨识数组及运算结果须全部有限。")
    return array


def _times(value, count, dt):
    times = _array(value, 1)
    if (times.shape != (count + 1,) or times[0] != 0
            or not np.all(np.diff(times) > 0)
            or not np.allclose(times, np.arange(count + 1) * dt, rtol=0, atol=dt * 1e-8)):
        raise ValueError("各轨迹时间须从零开始且匹配固定秒采样周期；不插值。")


@dataclass(frozen=True)
class _IdentifiedPOD:
    basis: np.ndarray
    mean: np.ndarray
    A: np.ndarray
    B: np.ndarray
    drift: np.ndarray
    C: np.ndarray
    D: np.ndarray
    output_offset: np.ndarray
    sample_period_seconds: float
    identity_sha256: str

    def rollout(self, initial_state, controls, *, times_seconds):
        x, u = _array(initial_state, 1), _array(controls, 2)
        n, r = self.basis.shape
        count = len(u)
        if x.shape != (n,) or u.shape[1] != self.B.shape[1] or not 1 <= count <= 10000:
            raise ValueError("辨识预测初态、控制维数或步数不匹配。")
        _times(times_seconds, count, self.sample_period_seconds)
        cost = identification_rollout_cost(count, n, r, self.B.shape[1], len(self.C))
        if cost["return_elements"] > 1048576 or cost["multiply_adds"] > 50000000:
            raise ValueError("辨识预测超过元素/运算预算。")
        z = np.empty((count + 1, r))
        y = np.empty((count, len(self.C)))
        z[0] = (x - self.mean) @ self.basis
        with np.errstate(over="ignore", invalid="ignore"):
            for index in range(count):
                y[index] = self.C @ z[index] + self.D @ u[index] + self.output_offset
                z[index + 1] = self.A @ z[index] + self.B @ u[index] + self.drift
            states = z @ self.basis.T + self.mean
        return {"coefficients": _array(z, 2), "states": _array(states, 2), "outputs": _array(y, 2),
                "times_seconds": _array(times_seconds, 1), "identity_sha256": self.identity_sha256}

    def evaluate_trajectory(self, initial_state, controls, *, times_seconds, reference_states, reference_outputs):
        """Compare an open-loop prediction; reference arrays never drive rollout.

        Numeric comparison does not certify train/test independence. The caller
        must bind dataset provenance and split identity at the delivery boundary.
        """
        states, outputs = _array(reference_states, 2), _array(reference_outputs, 2)
        prediction = self.rollout(initial_state, controls, times_seconds=times_seconds)
        if states.shape != prediction["states"].shape or outputs.shape != prediction["outputs"].shape:
            raise ValueError("参考轨迹要求T+1状态及T起点输出，不广播或截断。")
        initial = _array(initial_state, 1)
        if not np.array_equal(states[0], initial):
            raise ValueError("参考轨迹初态必须与预测初态相同。")
        return {"identification_identity_sha256": self.identity_sha256,
                "interval_count": len(prediction["outputs"]),
                "state_error": coordinate_errors(prediction["states"], states),
                "output_error": coordinate_errors(prediction["outputs"], outputs),
                "initial_projection_residual": (initial - prediction["states"][0]).tolist(),
                "evaluation_scope": "supplied_trajectory_only"}


def _bind_numeric(digest, array):
    digest.update(json.dumps(list(array.shape)).encode())
    digest.update(array.astype("<f8").tobytes())


def _prepare_identification(basis, mean, trajectories, *, sample_period_seconds):
    """Original bounded preparation shared by design inspection and fitting."""
    if (isinstance(sample_period_seconds, bool) or not isinstance(sample_period_seconds, (int, float))
            or not np.isfinite(sample_period_seconds) or sample_period_seconds <= 0):
        raise ValueError("采样周期必须是有限正数秒。")
    dt = float(sample_period_seconds)
    v, center = _array(basis, 2), _array(mean, 1)
    n, r = v.shape
    if n * r * r > 50000000:
        raise ValueError("固定基底正交核验超过运算预算。")
    if (not 1 <= n <= 2048 or not 1 <= r <= min(n, 256) or center.shape != (n,)
            or not np.allclose(v.T @ v, np.eye(r), rtol=0, atol=1e-5)):
        raise ValueError("辨识要求固定欧氏正交基底及匹配均值。")
    if not isinstance(trajectories, (list, tuple)) or not 1 <= len(trajectories) <= 128:
        raise ValueError("须提供1至128条独立训练轨迹。")
    design, targets = [], []
    rows = elements = 0
    m = p = None
    digest = hashlib.sha256(json.dumps({"contract": "pod-discrete-affine-identification-v1", "dt": dt},
                                     sort_keys=True).encode())

    _bind_numeric(digest, v)
    _bind_numeric(digest, center)
    for trajectory in trajectories:
        if not isinstance(trajectory, dict) or set(trajectory) != {"states", "controls", "outputs", "times_seconds"}:
            raise ValueError("辨识轨迹字段须精确包含states/controls/outputs/times_seconds。")
        x, u, y = (_array(trajectory[name], 2) for name in ("states", "controls", "outputs"))
        count = len(u)
        m, p = (u.shape[1], y.shape[1]) if m is None else (m, p)
        if (not 1 <= count <= 10000 or not 1 <= m <= 128 or not 1 <= p <= 512
                or x.shape != (count + 1, n) or u.shape != (count, m) or y.shape != (count, p)):
            raise ValueError("辨识轨迹状态/控制/输出维数不一致。")
        _times(trajectory["times_seconds"], count, dt)
        rows += count
        elements += x.size + u.size + y.size
        cost = identification_fit_cost([rows], n, r, m, p)
        width = cost["width"]
        if (rows > 10000 or elements > 1048576
                or cost["multiply_adds"] > 50000000):
            raise ValueError("辨识训练输入或最小二乘运算超过预算。")
        for array in (x, u, y):
            _bind_numeric(digest, array)
        with np.errstate(over="ignore", invalid="ignore"):
            z = _array((x - center) @ v, 2)
        design.append(np.column_stack((z[:-1], u, np.ones(count))))
        targets.append(np.column_stack((z[1:], y)))
    q, target = np.vstack(design), np.vstack(targets)
    if rows < width:
        raise ValueError("有效训练转移数少于待辨识特征数。")
    # Scale columns, not physical coordinates; undo scaling in returned operators.
    scale = np.max(np.abs(q), axis=0)
    if np.any(scale == 0):
        raise ValueError("训练数据激励不足：设计矩阵存在零列。")
    return dict(v=v, center=center, q=q, target=target, scale=scale, dt=dt,
                r=r, m=m, p=p, rows=rows, width=width, digest=digest)


def _check_identification_spectrum(rank, singular, width):
    if (len(singular) != width or not np.isfinite(singular).all() or rank != width
            or singular[-1] <= 0 or singular[0] / singular[-1] > 1e8):
        raise ValueError("训练数据激励不足或设计矩阵病态，拒绝不可辨识模型。")
    return float(singular[0] / singular[-1])


def inspect_identification_design(basis, mean, trajectories, *, sample_period_seconds):
    """Internal numerical prerequisites only, not fitting or full admission.

    Inspect the original orthonormal basis and column-scaled training design by
    SVD, without solving weights, constructing a model, or evaluating a rollout.
    Arithmetic/input limits are the existing fit limits, not a wall-clock SLA.
    A bounded worker is required before exposing this computation via HTTP.
    The actual fitter independently checks its own LAPACK rank/singular values;
    this observation must never be used to skip that final check.
    """
    prepared = _prepare_identification(basis, mean, trajectories,
                                       sample_period_seconds=sample_period_seconds)
    try:
        singular = np.linalg.svd(prepared["q"] / prepared["scale"], compute_uv=False)
    except np.linalg.LinAlgError as exc:
        raise ValueError("辨识设计矩阵奇异值检查未收敛。") from exc
    rank = int(np.count_nonzero(singular > singular[0] * 1e-8))
    condition = _check_identification_spectrum(rank, singular, prepared["width"])
    return dict(contract="pod-identification-design-inspection-v1", scope="training_design_only",
        numerical_prerequisites_verified=True, basis_orthonormal=True, design_rank=rank,
        scaled_condition_number=condition, rank_relative_cutoff=1e-8, condition_limit=1e8,
        basis_absolute_tolerance=1e-5, trajectory_count=len(trajectories), transition_count=prepared["rows"],
        design_width=prepared["width"], sample_period_seconds=prepared["dt"],
        training_input_sha256=prepared["digest"].hexdigest(), training_performed=False,
        full_execution_verified=False, physical_provenance_verified=False,
        description_zh="仅固定基底正交和训练设计矩阵可辨识性；未求解权重、推进或评估，不证明最终模型及业务效果。")


def identify_pod_dynamics(basis, mean, trajectories, *, sample_period_seconds):
    """Fit z[k+1]=A z[k]+B u[k]+f; y[k]=C z[k]+D u[k]+g.

    Each independent trajectory has states(T+1,n), controls(T,m), outputs(T,p),
    times_seconds(T+1). Fixed orthonormal basis(n,r)/mean(n) are supplied,
    never fitted using evaluation data. All trajectories here are training data.
    Column-scaled full-rank least squares, condition<=1e8; no silent ridge fallback.
    Returns an owned read-only predictor and training-only fit diagnostics.
    """
    prepared = _prepare_identification(basis, mean, trajectories,
                                       sample_period_seconds=sample_period_seconds)
    v, center, q, target, scale = (prepared[key] for key in ("v", "center", "q", "target", "scale"))
    dt, r, m, p, rows, width, digest = (prepared[key] for key in ("dt", "r", "m", "p", "rows", "width", "digest"))
    try:
        weights, _, rank, singular = np.linalg.lstsq(q / scale, target, rcond=1e-8)
    except np.linalg.LinAlgError as exc:
        raise ValueError("辨识最小二乘分解未收敛。") from exc
    _check_identification_spectrum(rank, singular, width)
    with np.errstate(over="ignore", invalid="ignore", divide="ignore"):
        weights = _array(weights / scale[:, None], 2)
        error = _array(q @ weights - target, 2)
        rmse = _array(np.sqrt(np.mean(error * error, axis=0)), 1)
    arrays = [v, center, weights[:r, :r].T, weights[r:r+m, :r].T, weights[-1, :r],
              weights[:r, r:].T, weights[r:r+m, r:].T, weights[-1, r:]]
    owned = []
    for array in arrays:
        frozen = np.frombuffer(array.astype("<f8").tobytes(), dtype="<f8").reshape(array.shape)
        owned.append(frozen)
        _bind_numeric(digest, frozen)
    model = _IdentifiedPOD(*owned, dt, digest.hexdigest())
    return model, {"contract": "pod-discrete-affine-identification-v1", "scope": "training_only",
                   "trajectory_count": len(trajectories), "transition_count": rows, "design_rank": int(rank),
                   "scaled_condition_number": float(singular[0] / singular[-1]),
                   "coefficient_rmse": rmse[:r].tolist(), "output_rmse": rmse[r:].tolist(),
                   "sample_period_seconds": dt, "identity_sha256": model.identity_sha256,
                   "description_zh": "固定基底的离散仿射辨识；训练残差不代表自由预测精度或稳定性。"}
